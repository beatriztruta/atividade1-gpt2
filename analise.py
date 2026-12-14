import argparse
import math
import os
import re
import string

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from evaluate import bytes_por_token, calc_bpb, load_model
from gpt import TokenizadorUFCG, create_dataloader_v1, ler_documentos, tokenizar_documentos

FUNCIONAIS = set("""a o as os um uma uns umas de do da dos das em no na nos nas num numa por pelo pela pelos
pelas para com sem sob sobre entre até ao aos à às e ou mas nem que se como quando porque pois porém já
não mais isso isto este esta estes estas esse essa esses essas seu sua seus suas lhe lhes ele ela eles elas
onde qual quais quem cujo cuja""".split())
PONTUACAO = set(string.punctuation) | set("–—“”‘’«»…°ºª•")

CITACAO = re.compile(r"\([A-ZÀ-Ý][^()]{0,150}?(?:,\s*|[A-ZÀ-Ý]\s)(?:19|20)\d{2}[a-z]?[^()]{0,60}\)"
                     r"|[A-ZÀ-Ý][\w\-]+(?: et al\.?)?\s?\((?:19|20)\d{2}[a-z]?(?:,\s*p\.\s*[\d\-]+)?\)")


def extrapolacao_rope(pasta_saida, docs, token_ids, device):
    linhas, curvas = [], {}
    bytes_token = bytes_por_token(docs, token_ids)

    for nome, contexto in [("vanilla", 256), ("rope", 256), ("rope", 512), ("rope", 1024)]:
        model, _ = load_model(os.path.join(pasta_saida, nome, "final.pt"), device)
        data_loader = create_dataloader_v1(
            token_ids, batch_size=8192 // contexto, max_length=contexto, stride=contexto,
            shuffle=False, drop_last=False)

        soma_por_posicao, janelas = torch.zeros(contexto, dtype=torch.float64), 0
        with torch.no_grad():
            for input_batch, target_batch in data_loader:
                logits = model(input_batch.to(device))
                losses = torch.nn.functional.cross_entropy(
                    logits.flatten(0, 1), target_batch.to(device).flatten(), reduction="none")
                soma_por_posicao += losses.view(target_batch.shape).sum(dim=0).double().cpu()
                janelas += len(input_batch)

        curvas[f"{nome} {contexto}"] = (soma_por_posicao / janelas).numpy()
        loss = soma_por_posicao.sum().item() / (janelas * contexto)
        linhas.append({"modelo": nome, "contexto": contexto, "loss": loss,
                       "ppl": math.exp(loss), "bpb": calc_bpb(loss, bytes_token)})

    pd.DataFrame(linhas).to_csv(os.path.join(pasta_saida, "rope_extrapolacao.csv"), index=False)

    plt.figure(figsize=(8, 4))
    for nome, curva in curvas.items():
        plt.plot(range(1, len(curva) + 1), pd.Series(curva).rolling(16, min_periods=1).mean(), label=nome, linewidth=1)
    plt.axvline(256, linestyle="--", color="gray")
    plt.xscale("log", base=2)
    plt.xlabel("Posição na janela")
    plt.ylabel("Loss média")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(pasta_saida, "rope_extrapolacao.png"), dpi=150)
    plt.close()


def uso_dos_especialistas(pasta_saida, nome):
    uso = pd.read_csv(os.path.join(pasta_saida, nome, "especialistas.csv"))
    camadas = uso["camada"].nunique()
    fig, eixos = plt.subplots(1, camadas, figsize=(3.5 * camadas, 3), sharey=True, layout="constrained")
    for camada, eixo in enumerate(eixos):
        tabela = uso[uso["camada"] == camada].pivot(index="especialista", columns="passo", values="fracao")
        imagem = eixo.imshow(tabela, aspect="auto", vmin=0, vmax=0.35)
        eixo.set_title(f"camada {camada}")
        eixo.set_xticks(range(len(tabela.columns)), tabela.columns, rotation=90, fontsize=7)
    eixos[0].set_ylabel("especialista")
    fig.colorbar(imagem, ax=eixos, label="fração dos tokens")
    fig.savefig(os.path.join(pasta_saida, f"{nome}_uso.png"), dpi=150)
    plt.close(fig)


def categoria_do_token(texto, proximo, em_citacao):
    if em_citacao:
        return "citação"
    if texto.strip().isdigit():
        return "número"
    if texto.strip() and all(c in PONTUACAO for c in texto.strip()):
        return "pontuação"
    if texto.startswith(" ") and texto.strip().lower() in FUNCIONAIS and not proximo[:1].isalpha():
        return "palavra funcional"
    return "outros"


def rotular_tokens(docs, centros, tokenizer):
    vocab = [tokenizer.decode([i]) for i in range(tokenizer.tok.get_vocab_size())]
    linhas = []
    for doc, centro in zip(docs, centros):
        encoding = tokenizer.tok.encode(doc)
        ids = encoding.ids + [tokenizer.eot_id]
        offsets = encoding.offsets + [(len(doc), len(doc))]
        citacoes = [m.span() for m in CITACAO.finditer(doc)]
        for i, (token_id, (inicio, fim)) in enumerate(zip(ids, offsets)):
            proximo = vocab[ids[i + 1]] if i + 1 < len(ids) else ""
            em_citacao = any(inicio < b and fim > a for a, b in citacoes)
            linhas.append((vocab[token_id], categoria_do_token(vocab[token_id], proximo, em_citacao), centro))
    return pd.DataFrame(linhas, columns=["token", "categoria", "centro"])


def especializacao(pasta_saida, nome, token_ids, rotulos, device):
    model, cfg = load_model(os.path.join(pasta_saida, nome, "final.pt"), device)
    data_loader = create_dataloader_v1(
        token_ids, batch_size=64, max_length=cfg["context_length"], stride=cfg["context_length"],
        shuffle=False, drop_last=False)

    escolhas = [[] for _ in model.moe_layers()]
    with torch.no_grad():
        for input_batch, _ in data_loader:
            model(input_batch.to(device))
            for camada, layer in enumerate(model.moe_layers()):
                escolhas[camada].append(layer.topk_indices.cpu().numpy())

    tabelas, tipicos = [], []
    fig, eixos = plt.subplots(2, len(escolhas), figsize=(3.8 * len(escolhas), 7.5), layout="constrained")
    for camada, escolha in enumerate(escolhas):
        escolha = np.concatenate(escolha)
        dados = rotulos.iloc[:len(escolha)]
        dados = pd.concat([dados.assign(especialista=escolha[:, k]) for k in range(escolha.shape[1])],
                          ignore_index=True)

        for linha, grupo in enumerate(["categoria", "centro"]):
            tabela = pd.crosstab(dados[grupo], dados["especialista"], normalize="index")
            eixo = eixos[linha, camada]
            eixo.imshow(tabela, aspect="auto", vmin=0, vmax=0.35)
            eixo.set_yticks(range(len(tabela)), tabela.index, fontsize=7)
            eixo.set_xticks(range(tabela.shape[1]), tabela.columns)
            eixo.set_title(f"camada {camada}: {grupo}", fontsize=9)
            for i in range(tabela.shape[0]):
                for j in range(tabela.shape[1]):
                    eixo.text(j, i, f"{tabela.iat[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white")
            tabelas.append(tabela.rename_axis(index="nome", columns=None).reset_index()
                           .assign(camada=camada, grupo=grupo))

        contagem = pd.crosstab(dados["token"], dados["especialista"])
        total = contagem.sum(axis=1)
        frequentes = contagem[total >= 200 * escolha.shape[1]]  # tokens com 200 ocorrências ou mais
        fracao = frequentes.div(frequentes.sum(axis=1), axis=0)
        for especialista in fracao.columns:
            for token, valor in fracao[especialista].nlargest(10).items():
                tipicos.append({"camada": camada, "especialista": especialista,
                                "token": repr(token), "fracao": valor})

    fig.suptitle(f"{nome}: para quais especialistas vão os tokens de cada grupo")
    fig.savefig(os.path.join(pasta_saida, f"{nome}_especializacao.png"), dpi=150)
    plt.close(fig)
    pd.concat(tabelas).to_csv(os.path.join(pasta_saida, f"{nome}_especializacao.csv"), index=False)
    pd.DataFrame(tipicos).to_csv(os.path.join(pasta_saida, f"{nome}_tokens.csv"), index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dados", default="corpus")
    parser.add_argument("--saida", default="runs")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = TokenizadorUFCG(os.path.join(args.dados, "tokenizer_16k", "tokenizer.json"))
    docs = ler_documentos(os.path.join(args.dados, "val.txt"))
    token_ids = tokenizar_documentos(docs, tokenizer)

    extrapolacao_rope(args.saida, docs, token_ids, device)

    metadados = pd.read_parquet(os.path.join(args.dados, "val.parquet"))
    assert metadados["texto"].str.strip().tolist() == [doc.strip() for doc in docs]
    rotulos = rotular_tokens(docs, metadados["sigla_centro"], tokenizer)
    assert len(rotulos) == len(token_ids)

    for nome in ("moe_ativos", "moe_totais"):
        uso_dos_especialistas(args.saida, nome)
        especializacao(args.saida, nome, token_ids, rotulos, device)


if __name__ == "__main__":
    main()
