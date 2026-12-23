"""Make the complete synthetic demonstration corpus and its byte BPE offline."""
import argparse
from pathlib import Path
from random import Random

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def records():
    r = Random(2201)
    sites = "青峰 河口 白塔 北岭 东溪 西堤 南湾 星港".split()
    stations = "Ridge Wharf Tower Hills Creek Bank Bay Port".split()
    skies = "晴 雨 多云 阴 雾 雪".split()
    weather = "clear rainy cloudy overcast foggy snowy".split()
    for i in range(6400):
        a, b = r.sample(range(8), 2)
        w = r.randrange(6)
        hour = r.randrange(24)
        n = 1 + r.randrange(24)
        color = r.choice(["red", "amber", "blue", "green"])
        if i % 2:
            yield (f"{hour}时，{sites[a]}站的记录员向{sites[b]}发报。"
                   f"天气为{skies[w]}，共看到{n}盏灯。"
                   f"{sites[b]}收到消息，把{sites[a]}的数字{n}写在表上。\n")
        else:
            yield (f"At {hour}:00, {stations[a]} reported {weather[w]} skies to {stations[b]}. "
                   f"The observer counted {n} {color} lights. "
                   f"At {stations[b]}, the log for {stations[a]} now reads {n}.\n")


def build():
    rows = list(records())
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=8192, min_frequency=2, show_progress=False,
                                  special_tokens=["[PAD]", "[BOS]", "[EOS]", "[UNK]"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    # Synthetic station call signs expand the tokenizer alphabet only.
    # The next-token training corpus consists exclusively of the reports above.
    signs = [f" station{chr(97+i)}{chr(97+j)}{chr(97+k)}" for i in range(16)
             for j in range(26) for k in range(26)]
    tok.train_from_iterator(rows + signs * 2, trainer=trainer)
    if tok.get_vocab_size() != 8192:
        raise RuntimeError("Unexpected BPE size")
    return "".join(rows).encode("utf-8"), tok.to_str().encode("utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=Path("runs/rebuild"))
    args = p.parse_args()
    corpus, vocab = build()
    args.folder.mkdir(exist_ok=True, parents=True)
    for name, raw in [("reports.txt", corpus), ("tokenizer.json", vocab)]:
        with (args.folder / name).open("xb") as out:
            out.write(raw)
    print("Generated 6,400 synthetic reports and an 8,192-entry BPE in", args.folder)
