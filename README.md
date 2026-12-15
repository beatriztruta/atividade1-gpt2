# Atividade 1: GPT-2 do zero em português (pós-graduação)

## Preparação

Requer Python 3.11 ou superior. Os resultados entregues foram obtidos no Google Colab, em uma GPU Tesla T4, com PyTorch 2.14.1; cada treino levou de 3 a 5 minutos.

    git clone https://github.com/beatriztruta/atividade1-gpt2.git
    cd atividade1-gpt2
    pip install -r requirements.txt
    pip install --no-deps llms-from-scratch==1.0.20

Baixar o corpus da disciplina e descompactar na pasta `corpus/`:

    pip install gdown
    gdown 1bwMhXvZK0QXUrbeXQLq3cmyGuQGfZ2Ch -O corpus.zip
    unzip -q corpus.zip -d corpus

## Experimentos

A pasta `runs/` guarda os logs dos treinos entregues, e um treino cujo `resumo.json` já existe é pulado. Por isso, a reprodução grava em outra pasta, `reproducao/`. Um comando por experimento:

    python gpt_train.py benchmark  --dados corpus --saida reproducao
    python gpt_train.py vanilla    --dados corpus --saida reproducao
    python gpt_train.py moe_ativos --dados corpus --saida reproducao
    python gpt_train.py moe_totais --dados corpus --saida reproducao
    python gpt_train.py rope       --dados corpus --saida reproducao
    python analise.py              --dados corpus --saida reproducao

A análise (extrapolação do RoPE e especialistas do MoE) precisa dos quatro treinos prontos. Repetir o comando de um treino interrompido retoma do último checkpoint. A semente é fixa, mas na GPU os valores podem variar um pouco entre execuções, e o SHA-256 de um modelo treinado de novo não precisa coincidir com o da tabela abaixo.

## Avaliação dos checkpoints entregues

Os checkpoints do modelo vanilla e do melhor modelo (RoPE) estão na release `v1`:

    curl -L -o runs/vanilla/final.pt https://github.com/beatriztruta/atividade1-gpt2/releases/download/v1/vanilla_final.pt
    curl -L -o runs/rope/final.pt https://github.com/beatriztruta/atividade1-gpt2/releases/download/v1/rope_final.pt

Na validação, o BPB deve ficar próximo de 1,439 (vanilla) e 1,299 (RoPE):

    python evaluate.py corpus/val.txt --checkpoint runs/vanilla/final.pt
    python evaluate.py corpus/val.txt --checkpoint runs/rope/final.pt

Para outro arquivo, como o conjunto de teste, basta trocar o caminho. O `evaluate.py` também imprime o SHA-256 do checkpoint.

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
