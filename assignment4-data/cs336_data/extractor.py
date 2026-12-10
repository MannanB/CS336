from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import detect_encoding
import fasttext, re, nltk
from nltk.util import ngrams
import mmh3

EMAIL_REGEX = r"[\w.+%-]+@[\w.-]+\.[a-zA-Z]{2,}"
PHONE_REGEX = r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}(?!\w)"
OCTET = r"(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)"
IP_REGEX = rf"(?<![\w.])(?:{OCTET}\.){{3}}{OCTET}(?!\w|\.\d)"

loaded_models = {}
def load_model(path):
    if path in loaded_models:
        return loaded_models[path]
    loaded_models[path] = fasttext.load_model(path)
    return loaded_models[path]

def run_model(path, text):
    model = load_model(path)
    labels, probabilities = model.predict(text)
    return max(zip(labels, probabilities), key=lambda a: a[1])

def extract_text_from_html_bytes(raw_html: bytes):
    enc = detect_encoding(raw_html)
    str_html = raw_html.decode(encoding=enc, errors="ignore")
    text = extract_plain_text(str_html)
    return text

def identify_language(text):
    return run_model("./local-shared-data/classifiers/lid.176.bin", text)

def mask_emails(text):
    return re.subn(EMAIL_REGEX, "|||EMAIL_ADDRESS|||", text)

def mask_phone_numbers(text):
    return re.subn(PHONE_REGEX, "|||PHONE_NUMBER|||", text)

def mask_ips(text):
    return re.subn(IP_REGEX, "|||IP_ADDRESS|||", text)

def identify_NSFW(text):
    return run_model("./local-shared-data/classifiers/dolma_fasttext_nsfw_jigsaw_model.bin", text)

def identify_hate_speech(text):
    return run_model("./local-shared-data/classifiers/dolma_fasttext_hatespeech_jigsaw_model.bin", text)

def identify_quality_filter(text):
    return run_model("./local-shared-data/quality-classifier.bin", text)

def gopher_quality_filter(text):
    words = nltk.word_tokenize(text)

    if len(words) < 50: return False
    if len(words) > 100_000: return False

    lens = [len(w) for w in words]

    if not (3 <= sum(lens) / len(words) <= 10): return False

    num_words_at_least_one_alpa_char = 0
    for w in words:
        for c in words:
            if c.isalpha():
                num_words_at_least_one_alpa_char += 1
                break

    if num_words_at_least_one_alpa_char / len(words) < .8: return False

    lines = text.split("\n")
    num_ellipse_ending = 0
    for line in lines:
        if line.strip()[-3:] == "...":
            num_ellipse_ending += 1
        
    if num_ellipse_ending / len(lines) > .3: return False

    return True

def line_dedup(in_files, out_dir):
    lines_seen = set()
    lines_duplicated = set()

    for file in in_files:
        with open(file, "r") as f:
            for line in f.readlines():
                hashed = hash(line)
                if hashed in lines_seen:
                    lines_duplicated.add(hashed)
                lines_seen.add(hashed)

    for file in in_files:
        with open(file, "r") as f:
            unique_lines = ""
            for line in f.readlines():
                hashed = hash(line)
                if hashed in lines_duplicated:
                    continue
                unique_lines += line
        
        with open(out_dir+"/"+file.split("/")[-1], "w") as f:
            f.write(unique_lines)


import unicodedata

def normalize(text):
    text = text.lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(
        c for c in text
        if not unicodedata.category(c).startswith(("P", "M"))
    )
    return " ".join(text.split())

def hash_text(text, seed):
    return mmh3.hash(text, seed=seed, signed=False)

def get_ngrams(text, n):
    return {" ".join(g) for g in ngrams(normalize(text).split(), n)}

def get_min_hash(ngrams, seed):
    return min(hash_text(ngram, seed) for ngram in ngrams)

def approx_jaccard(sig1, sig2):
    num_same = 0
    for x in range(len(sig1)):
        if sig1[x] == sig2[x]:
            num_same += 1
    return num_same / len(sig1)

def minhash_dedup(in_files, num_hashes, num_bands, n_gram_length, out_dir, jaccard_threshold=0.6):
    band_size = num_hashes // num_bands
    band_clusters = {}
    same_docs = []
    doc_idxs = {}

    for file in in_files:
        with open(file, "r") as f:
            text = normalize(f.read())

            ngrams = get_ngrams(text, n_gram_length)
            minhashes = [get_min_hash(ngrams, 42+n) for n in range(num_hashes)]
            bands = [tuple(minhashes[n*band_size:(n+1)*band_size]) for n in range(num_bands)]

            for band in bands:
                if band not in band_clusters:
                    band_clusters[band] = []
                for other_file, other_sig in band_clusters[band]:
                    if approx_jaccard(minhashes, other_sig) > jaccard_threshold:
                        if other_file in doc_idxs and file in doc_idxs:
                            # merger, we will just make one empty
                            same_docs[doc_idxs[file]] += same_docs[doc_idxs[other_file]]
                            for doc in same_docs[doc_idxs[other_file]]:
                                doc_idxs[doc] = doc_idxs[file]
                            same_docs[doc_idxs[other_file]] = []
                            continue

                        # add one to one other
                        if file in doc_idxs:
                            doc_idxs[other_file] = doc_idxs[file]
                            same_docs[doc_idxs[file]].append(other_file)
                            continue
                        if file in doc_idxs:
                            doc_idxs[file] = doc_idxs[other_file]
                            same_docs[doc_idxs[other_file]].append(file)
                            continue

                        # shouldnt be possible lol
                        same_docs.append([other_file, file])
                        doc_idxs[file] = len(same_docs)-1
                        doc_idxs[other_file] = len(same_docs)-1

                band_clusters[band].append((file, minhashes))

            # after checking all bands; found no current similiry
            if file not in doc_idxs:
                same_docs.append([file])
                doc_idxs[file] = len(same_docs)-1

    # take 1 doc from every same doc bucket
    for docs in same_docs:
        if len(docs) == 0: continue
        with open(docs[0], "r") as f:
            text = f.read()
        with open(out_dir+"/"+docs[0].split("/")[-1], "w") as f:
            f.write(text)




