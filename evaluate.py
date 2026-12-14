import argparse
import hashlib
import math

import numpy as np
import torch
from llms_from_scratch.ch05 import calc_loss_batch

from gpt import GPTModel, TokenizadorUFCG, ler_documentos, tokenizar_documentos


def calc_loss_loader(data_loader, model, device):

    total_loss, total_tokens = 0., 0
    with torch.no_grad():
        for input_batch, target_batch in data_loader:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item() * target_batch.numel()
            total_tokens += target_batch.numel()
    return total_loss / total_tokens


def lotes_do_texto(token_ids, context_length, batch_size=32):
    ids = torch.from_numpy(token_ids.astype(np.int64))
    entradas, alvos = ids[:-1], ids[1:]
    n = len(entradas) // context_length * context_length
    lotes = []
    if n > 0:
        lotes = list(zip(entradas[:n].view(-1, context_length).split(batch_size),
                         alvos[:n].view(-1, context_length).split(batch_size)))
    if n < len(entradas):
        lotes.append((entradas[None, n:], alvos[None, n:]))
    return lotes


def bytes_por_token(docs, token_ids):

    total_bytes = sum(len(doc.encode("utf-8")) + 1 for doc in docs)
    return total_bytes / len(token_ids)


def calc_bpb(loss, bytes_token):
    return loss / math.log(2) / bytes_token


def sha256(caminho):
    with open(caminho, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_model(caminho, device):
    checkpoint = torch.load(caminho, map_location=device, weights_only=True)
    model = GPTModel(checkpoint["cfg"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint["cfg"]


def main():
    parser = argparse.ArgumentParser(description="Loss, perplexidade e BPB de um checkpoint num arquivo de texto.")
    parser.add_argument("texto", help="arquivo .txt no formato do corpus")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizador", default="corpus/tokenizer_16k/tokenizer.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(args.checkpoint, device)
    tokenizer = TokenizadorUFCG(args.tokenizador)

    docs = ler_documentos(args.texto)
    token_ids = tokenizar_documentos(docs, tokenizer)
    loss = calc_loss_loader(lotes_do_texto(token_ids, cfg["context_length"]), model, device)

    print(f"SHA-256: {sha256(args.checkpoint)}")
    print(f"Loss: {loss:.4f}")
    print(f"Perplexidade: {math.exp(loss):.2f}")
    print(f"BPB: {calc_bpb(loss, bytes_por_token(docs, token_ids)):.4f}")


if __name__ == "__main__":
    main()
