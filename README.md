# Atividade 1: GPT-2 do zero em português (pós-graduação)

## Preparação

    pip install -r requirements.txt
    pip install --no-deps llms-from-scratch

Baixar o corpus da disciplina e descompactar na pasta `corpus/`:

    pip install gdown
    gdown 1bwMhXvZK0QXUrbeXQLq3cmyGuQGfZ2Ch -O corpus.zip
    unzip -q corpus.zip -d corpus

## Experimentos

    python gpt_train.py benchmark  --dados corpus --saida runs
    python gpt_train.py vanilla    --dados corpus --saida runs
    python gpt_train.py moe_ativos --dados corpus --saida runs
    python gpt_train.py moe_totais --dados corpus --saida runs
    python gpt_train.py rope       --dados corpus --saida runs
    python analise.py --dados corpus --saida runs

A análise precisa dos quatro treinos prontos. Repetir o comando de um treino interrompido retoma do último checkpoint.

## Avaliação

    python evaluate.py corpus/test.txt --checkpoint runs/vanilla/final.pt
    python evaluate.py corpus/test.txt --checkpoint runs/rope/final.pt

## Checkpoints

Os checkpoints finais do modelo vanilla e do melhor modelo (RoPE) ficam na release `v1` deste repositório. Salvar `vanilla_final.pt` como `runs/vanilla/final.pt` e `rope_final.pt` como `runs/rope/final.pt`. Os hashes estão na tabela abaixo.

## Arquivos

- `gpt.py`: tokenizador, dataset e modelo (vanilla, MoE e RoPE)
- `gpt_train.py`: treino, checkpoint e benchmark
- `evaluate.py`: loss, perplexidade e BPB
- `analise.py`: extrapolação de contexto e especialistas do MoE
- `runs/`: logs, configurações (`resumo.json`), amostras e figuras
- `Atividade1_Ana_Truta.ipynb`: notebook do Colab, com as saídas

## SHA-256 dos checkpoints finais

| experimento | SHA-256 de final.pt |
|---|---|
| vanilla | `110bf83dc58b2122e1ec8a145a703c00cf47dd8bcc29096aef3770100dc6d605` |
| moe_ativos | `ab4ba8080cbfcac9152cb207d7e28e9930bc052637ee33ca042c0c6c56d280b5` |
| moe_totais | `2c0bd090cda45379fcba12eb4fa03fca7155fcc5746159f25efe9304fbcbc562` |
| rope | `b8401f14661cb9d35ebd39ccc5213fb350a503fe5f7c3af50c7edd5ea88a2b34` |
