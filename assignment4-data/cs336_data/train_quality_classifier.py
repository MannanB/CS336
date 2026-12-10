from warcio.archiveiterator import ArchiveIterator
import gzip, subprocess, os, random, fasttext, tqdm

from cs336_data.extractor import (
    extract_text_from_html_bytes,
    gopher_quality_filter,
    identify_hate_speech,
    identify_language,
    identify_NSFW,
)

def load_warc_file(warc_file):
    positive_texts = []
    with open(warc_file, "rb") as f:
        for record in tqdm.tqdm(ArchiveIterator(f), desc=warc_file):
            if record.rec_type != "response" or record.http_headers is None:
                continue
            content_type = record.http_headers.get_header("Content-Type") or ""
            if "text/html" not in content_type.lower():
                continue

            text = extract_text_from_html_bytes(record.content_stream().read())
            one_line = " ".join(text.splitlines())
            if identify_language(one_line)[0] != "__label__en":
                continue
            if identify_NSFW(one_line)[0] == "__label__nsfw":
                continue
            if identify_hate_speech(one_line)[0] == "__label__toxic":
                continue
            if not gopher_quality_filter(text):
                continue
            positive_texts.append(one_line)

    return positive_texts

def get_wiki_warc_file():
    wiki_dir = "./local-shared-data/wiki"
    url_file = wiki_dir + "/enwiki-20260501-reference-url-sample.txt.gz"
    output_base = wiki_dir + "/wiki_positive"

    if os.path.exists(output_base+".warc.gz"):
        return output_base+".warc.gz"

    with gzip.open(url_file, "rt", encoding="utf-8") as urls:
        result = subprocess.run(
            [
                "wget",
                "--input-file=-",
                f"--warc-file={output_base}",
                "--output-document=/dev/null",
                "--timeout=8",
                "--tries=1",
            ],
            input=urls.read(),
            text=True,
        )

    output = output_base+".warc.gz"
    return output

def build_dataset():
    cc_texts = load_warc_file("./local-shared-data/CC/example.warc.gz")
    wiki_texts = load_warc_file(get_wiki_warc_file())

    sampled_cc_texts = random.sample(cc_texts, k=len(wiki_texts))

    dataset = []
    for text in wiki_texts:
        dataset.append((text, True))
    for text in sampled_cc_texts:
        dataset.append((text, False))

    with open("./local-shared-data/quality-train.txt", "w", encoding="utf-8") as f:
        for text in tqdm.tqdm(wiki_texts, desc="write lables 1"):
            f.write(f"__label__{1} {text}\n")
        for text in tqdm.tqdm(sampled_cc_texts, desc="write lables 0"):
            f.write(f"__label__{0} {text}\n")

def train_fast_text_classifier():
    if not os.path.exists("./local-shared-data/quality-train.txt"):
        build_dataset()

    model = fasttext.train_supervised(
        input="./local-shared-data/quality-train.txt",
        lr=0.5,
        epoch=50,
        wordNgrams=2,
        dim=100,
        loss="softmax",
        minCount=1,
        thread=1
    )

    model.save_model("./local-shared-data/quality-classifier.bin")

if __name__ == "__main__":
    train_fast_text_classifier()




    
