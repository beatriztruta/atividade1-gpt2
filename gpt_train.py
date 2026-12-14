import argparse
import json
import math
import os
import time

import pandas as pd
import torch
from llms_from_scratch.ch05 import calc_loss_batch, generate, text_to_token_ids, token_ids_to_text

from evaluate import bytes_por_token, calc_bpb, calc_loss_loader, sha256
from gpt import (GPTModel, TokenizadorUFCG, count_parameters, create_dataloader_v1,
                 ler_documentos, tokenizar_documentos)

BASE_CONFIG = {
    "vocab_size": 16000,
    "context_length": 256,
    "emb_dim": 256,
    "n_heads": 4,
    "n_layers": 4,
    "drop_rate": 0.1,
    "qkv_bias": False,
    "hidden_dim": 1024,
    "num_experts": 0,
    "num_experts_per_tok": 0,
    "rope": False,
    "flash_attn": True,
}

EXPERIMENTS = {
    "vanilla": {},
    "moe_ativos": {"num_experts": 8, "num_experts_per_tok": 2, "hidden_dim": 512},
    "moe_totais": {"num_experts": 8, "num_experts_per_tok": 2, "hidden_dim": 128},
    "rope": {"rope": True},
}

SETTINGS = {
    "batch_size": 128,
    "initial_lr": 1e-5,
    "peak_lr": 1e-3,
    "min_lr": 1e-4,
    "warmup_frac": 0.1,
    "weight_decay": 0.1,
    "aux_coef": 0.01,
    "log_freq": 10,
    "save_freq": 200,
    "seed": 123,
}

OTIMIZADO = {"amp": True, "flash_attn": True, "fused": True, "compile": True}

BENCHMARK = {
    "livro (fp32)": {"amp": False, "flash_attn": False, "fused": False, "compile": False},
    "+ fp16": {"amp": True, "flash_attn": False, "fused": False, "compile": False},
    "+ flash attention": {"amp": True, "flash_attn": True, "fused": False, "compile": False},
    "+ AdamW fused": {"amp": True, "flash_attn": True, "fused": True, "compile": False},
    "+ torch.compile": OTIMIZADO,
}

PROMPTS = ["Nos últimos anos,", "Este trabalho tem como objetivo", "No contexto brasileiro,"]
DECODIFICACOES = {"gulosa": {}, "temperature=0.8, top_k=50": {"temperature": 0.8, "top_k": 50}}


def preparar_dados(pasta_corpus, tokenizer):
    token_ids = {}
    for split in ("train", "val"):
        docs = ler_documentos(os.path.join(pasta_corpus, f"{split}.txt"))
        token_ids[split] = tokenizar_documentos(docs, tokenizer)
    return token_ids["train"], token_ids["val"]



def calculate_lr(global_step, warmup_steps, total_steps, initial_lr, peak_lr, min_lr):
    if global_step < warmup_steps:
        lr_increment = (peak_lr - initial_lr) / warmup_steps
        return initial_lr + global_step * lr_increment
    progress = (global_step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + (peak_lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


def create_optimizer(model, fused):

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": SETTINGS["weight_decay"]},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=SETTINGS["peak_lr"], fused=fused and torch.cuda.is_available())


def train_step(model, forward_model, input_batch, target_batch, optimizer, scaler, device,
               global_step, warmup_steps, total_steps, use_amp):
    lr = calculate_lr(global_step, warmup_steps, total_steps,
                      SETTINGS["initial_lr"], SETTINGS["peak_lr"], SETTINGS["min_lr"])
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    optimizer.zero_grad()
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        loss = calc_loss_batch(input_batch, target_batch, forward_model, device)
    aux_loss = model.moe_aux_loss()
    scaler.scale(loss + SETTINGS["aux_coef"] * aux_loss).backward()


    if global_step >= warmup_steps:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    scaler.step(optimizer)
    scaler.update()
    return loss.detach(), aux_loss.detach(), lr


def gerar_amostras(model, tokenizer, device, context_size):
    model.eval()
    amostras = {}
    for prompt in PROMPTS:
        amostras[prompt] = {}
        for nome, kwargs in DECODIFICACOES.items():
            torch.manual_seed(123)
            token_ids = generate(
                model=model, idx=text_to_token_ids(prompt, tokenizer).to(device),
                max_new_tokens=60, context_size=context_size, eos_id=tokenizer.eot_id, **kwargs)
            amostras[prompt][nome] = token_ids_to_text(token_ids, tokenizer)
    return amostras


def train_model(nome, pasta_corpus, pasta_saida):
    pasta = os.path.join(pasta_saida, nome)
    os.makedirs(pasta, exist_ok=True)
    arquivo_resumo = os.path.join(pasta, "resumo.json")
    arquivo_checkpoint = os.path.join(pasta, "checkpoint.pt")
    if os.path.exists(arquivo_resumo):
        print(f"{nome} já foi treinado")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    use_amp = OTIMIZADO["amp"] and use_cuda
    cfg = dict(BASE_CONFIG, **EXPERIMENTS[nome])

    tokenizer = TokenizadorUFCG(os.path.join(pasta_corpus, "tokenizer_16k", "tokenizer.json"))
    train_ids, val_ids = preparar_dados(pasta_corpus, tokenizer)
    bytes_token = bytes_por_token(ler_documentos(os.path.join(pasta_corpus, "val.txt")), val_ids)

    batch_size, context_length = SETTINGS["batch_size"], cfg["context_length"]
    train_loader = create_dataloader_v1(
        train_ids, batch_size, context_length, context_length, seed=SETTINGS["seed"])
    val_loader = create_dataloader_v1(
        val_ids, batch_size, context_length, context_length, shuffle=False, drop_last=False)

    torch.manual_seed(SETTINGS["seed"])
    model = GPTModel(cfg).to(device)
    optimizer = create_optimizer(model, OTIMIZADO["fused"])
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    forward_model = torch.compile(model) if OTIMIZADO["compile"] else model

    total_steps = len(train_loader)
    warmup_steps = int(SETTINGS["warmup_frac"] * total_steps)
    eval_steps = {round(total_steps * i / 10) for i in range(1, 11)}
    tokens_por_passo = batch_size * context_length
    total_params, active_params = count_parameters(model)

    global_step, tempo_anterior = -1, 0.0
    historico = {"treino": [], "validacao": [], "especialistas": []}

    if os.path.exists(arquivo_checkpoint):
        checkpoint = torch.load(arquivo_checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        global_step = checkpoint["global_step"]
        tempo_anterior = checkpoint["tempo"]
        historico = checkpoint["historico"]
        for layer, counts in zip(model.moe_layers(), checkpoint["expert_counts"]):
            layer.expert_counts.copy_(counts)
        torch.set_rng_state(checkpoint["rng"].cpu())
        if use_cuda:
            torch.cuda.set_rng_state(checkpoint["rng_cuda"].cpu())
        print(f"Retomando do passo {global_step + 1} de {total_steps}")
    else:
        print(f"{nome}: {total_params:,} parâmetros ({active_params:,} ativos) | {total_steps} passos")

    def salvar_logs():
        for chave, linhas in historico.items():
            if linhas:
                pd.DataFrame(linhas).to_csv(os.path.join(pasta, f"{chave}.csv"), index=False)

    def avaliar(passos_feitos):
        for i, layer in enumerate(model.moe_layers()):
            if layer.expert_counts.sum() > 0:
                fracoes = (layer.expert_counts / layer.expert_counts.sum()).tolist()
                for especialista, fracao in enumerate(fracoes):
                    historico["especialistas"].append(
                        {"passo": passos_feitos, "camada": i, "especialista": especialista, "fracao": fracao})
                layer.expert_counts.zero_()

        model.eval()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            val_loss = calc_loss_loader(val_loader, model, device)
        model.train()

        linha = {"passo": passos_feitos, "tokens": passos_feitos * tokens_por_passo,
                 "loss": val_loss, "ppl": math.exp(val_loss), "bpb": calc_bpb(val_loss, bytes_token)}
        historico["validacao"].append(linha)
        salvar_logs()
        print(f"Passo {passos_feitos:4d}/{total_steps} | val loss {val_loss:.4f} | BPB {linha['bpb']:.4f}")

    def salvar_checkpoint():
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "global_step": global_step,
            "tempo": tempo_anterior + time.time() - inicio,
            "historico": historico,
            "expert_counts": [layer.expert_counts for layer in model.moe_layers()],
            "rng": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state() if use_cuda else None,
        }, arquivo_checkpoint + ".tmp")
        os.replace(arquivo_checkpoint + ".tmp", arquivo_checkpoint)

    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    inicio = time.time()
    if global_step == -1:
        avaliar(0)

    model.train()
    inicio_intervalo, passos_intervalo = time.time(), 0

    for step, (input_batch, target_batch) in enumerate(train_loader):
        if step <= global_step:
            inicio_intervalo = time.time()
            continue
        global_step = step

        loss, aux_loss, lr = train_step(
            model, forward_model, input_batch, target_batch, optimizer, scaler, device,
            global_step, warmup_steps, total_steps, use_amp)
        passos_feitos = global_step + 1
        passos_intervalo += 1

        if passos_feitos % SETTINGS["log_freq"] == 0 or passos_feitos == total_steps:
            if use_cuda:
                torch.cuda.synchronize()
            historico["treino"].append({
                "passo": passos_feitos, "tokens": passos_feitos * tokens_por_passo, "lr": lr,
                "loss": loss.item(), "aux_loss": aux_loss.item(),
                "tokens_s": passos_intervalo * tokens_por_passo / (time.time() - inicio_intervalo),
                "mem_gb": torch.cuda.max_memory_allocated() / 1024**3 if use_cuda else 0.0})
            inicio_intervalo, passos_intervalo = time.time(), 0

        pausa = time.time()
        if passos_feitos in eval_steps:
            avaliar(passos_feitos)
        if passos_feitos % SETTINGS["save_freq"] == 0 or passos_feitos == total_steps:
            salvar_logs()
            salvar_checkpoint()
        inicio_intervalo += time.time() - pausa

    tempo_total = tempo_anterior + time.time() - inicio
    arquivo_final = os.path.join(pasta, "final.pt")
    torch.save({"cfg": cfg, "model": model.state_dict()}, arquivo_final)

    with open(os.path.join(pasta, "amostras.json"), "w", encoding="utf-8") as file:
        json.dump(gerar_amostras(model, tokenizer, device, context_length), file, ensure_ascii=False, indent=2)

    treino = pd.DataFrame(historico["treino"])
    validacao = historico["validacao"][-1]
    resumo = {
        "experimento": nome,
        "parametros": total_params,
        "parametros_ativos": active_params,
        "tokens_treino": total_steps * tokens_por_passo,
        "val_loss": validacao["loss"],
        "val_ppl": validacao["ppl"],
        "val_bpb": validacao["bpb"],
        "tokens_s": treino["tokens_s"].iloc[1:].median(),
        "mem_pico_gb": treino["mem_gb"].max(),
        "tempo_min": tempo_total / 60,
        "sha256": sha256(arquivo_final),
        "cfg": cfg,
        "settings": SETTINGS,
    }
    with open(arquivo_resumo, "w", encoding="utf-8") as file:
        json.dump(resumo, file, indent=2)
    print(f"Fim: {tempo_total / 60:.1f} min")


def medir_desempenho(otimizacoes, train_ids, device, num_steps=200, ignorar=20):
    use_cuda = device.type == "cuda"
    use_amp = otimizacoes["amp"] and use_cuda
    cfg = dict(BASE_CONFIG, flash_attn=otimizacoes["flash_attn"])
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    torch.manual_seed(SETTINGS["seed"])
    model = GPTModel(cfg).to(device)
    optimizer = create_optimizer(model, otimizacoes["fused"])
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    forward_model = torch.compile(model) if otimizacoes["compile"] else model
    train_loader = create_dataloader_v1(
        train_ids, SETTINGS["batch_size"], cfg["context_length"], cfg["context_length"], seed=SETTINGS["seed"])
    total_steps = len(train_loader)
    warmup_steps = int(SETTINGS["warmup_frac"] * total_steps)

    model.train()
    for step, (input_batch, target_batch) in zip(range(num_steps), train_loader):
        if step == ignorar:
            if use_cuda:
                torch.cuda.synchronize()
            inicio = time.time()
        train_step(model, forward_model, input_batch, target_batch, optimizer, scaler, device,
                   step, warmup_steps, total_steps, use_amp)
    if use_cuda:
        torch.cuda.synchronize()
    tempo = time.time() - inicio

    tokens = (num_steps - ignorar) * SETTINGS["batch_size"] * cfg["context_length"]
    return {"tokens_s": tokens / tempo,
            "mem_pico_gb": torch.cuda.max_memory_allocated() / 1024**3 if use_cuda else 0.0}


def benchmark(pasta_corpus, pasta_saida):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = TokenizadorUFCG(os.path.join(pasta_corpus, "tokenizer_16k", "tokenizer.json"))
    train_ids, _ = preparar_dados(pasta_corpus, tokenizer)
    os.makedirs(pasta_saida, exist_ok=True)

    linhas = []
    for nome, otimizacoes in BENCHMARK.items():
        resultado = medir_desempenho(otimizacoes, train_ids, device)
        linhas.append({"configuracao": nome, **resultado})
        print(f"{nome:<20} {resultado['tokens_s']:>10,.0f} tokens/s | {resultado['mem_pico_gb']:.2f} GB")
    pd.DataFrame(linhas).to_csv(os.path.join(pasta_saida, "benchmark.csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experimento", choices=list(EXPERIMENTS) + ["benchmark"])
    parser.add_argument("--dados", default="corpus")
    parser.add_argument("--saida", default="runs")
    args = parser.parse_args()

    if args.experimento == "benchmark":
        benchmark(args.dados, args.saida)
    else:
        train_model(args.experimento, args.dados, args.saida)
