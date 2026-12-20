"""
S-inference of a Phase 2 VLM (05_Advanced_Vision_Language_Models) on FL36 test images, public weights (transformers).

Two questions per image, greedy decoding, max 8 new tokens:
  count   "How many objects are in this image? Answer with a single number."     -> exact-match accuracy
          (reference: always answering the most common count of the test set)
  exist   "Is there a {name} in this image? Answer yes or no."  half the questions ask for a class that is present,
          half for one that is absent (seeded)                                       -> accuracy (chance 0.5)
Output check: answers parse (a number / yes-no) for >= 90 % of the questions.
Pass: completed, parse rate >= 0.9 and existence accuracy >= 0.55 (value = existence accuracy).

--task spatial (VLM_Scene_Reasoning): "Is the {A} to the left of the {B}? Answer yes or no." for two different
objects of the image whose box centres differ by >= 40 px horizontally; half the questions in each order (seeded).
Value = accuracy (chance 0.5), pass >= 0.55 with parse rate >= 0.9.
--load-4bit: bitsandbytes NF4 weights (for 3-4 B models on 8 GB).
"""

import argparse
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np
import torch
from PIL import Image

import p2common as P

NAMES = ("tshirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle_boot",
         *[chr(ord("A") + i) for i in range(26)])
SPOKEN = {"tshirt": "T-shirt", "trouser": "pair of trousers", "pullover": "pullover", "dress": "dress", "coat": "coat",
          "sandal": "sandal", "shirt": "shirt", "sneaker": "sneaker", "bag": "bag", "ankle_boot": "ankle boot",
          **{chr(ord("A") + i): f"letter {chr(ord('A') + i)}" for i in range(26)}}
WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}


def load_model(mid, dev, four_bit=False):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    kw = {"low_cpu_mem_usage": True}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
        kw["device_map"] = {"": 0}
        m = AutoModelForImageTextToText.from_pretrained(mid, **kw)
        return m.eval(), AutoProcessor.from_pretrained(mid)
    try:
        model = AutoModelForImageTextToText.from_pretrained(mid, dtype=torch.float16, **kw)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(mid, torch_dtype=torch.float16, **kw)
    return model.to(dev).eval(), AutoProcessor.from_pretrained(mid)


def ask(model, proc, img, q, dev):
    conv = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
    prompt = proc.apply_chat_template(conv, add_generation_prompt=True)
    inp = proc(images=img, text=prompt, return_tensors="pt").to(dev)
    if getattr(model.config, "model_type", "") == "gemma3":
        # transformers 4.57 builds Gemma 3's bidirectional image-token mask with an or_mask_function that needs
        # torch >= 2.6; we keep torch 2.5.1, so image tokens use the plain causal mask (noted in the result).
        inp.pop("token_type_ids", None)
    for k, v in inp.items():
        if torch.is_floating_point(v):
            inp[k] = v.to(torch.float16)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=8, do_sample=False)
    return proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip().lower()


def parse_count(s):
    s = s.lower()
    m = re.search(r"\d+", s)
    if m:
        return int(m.group())
    for w, v in WORDS.items():
        if re.search(rf"\b{w}\b", s):
            return v
    return None


def parse_yes(s):
    s = s.lower()
    if re.search(r"\byes\b", s):
        return True
    if re.search(r"\bno\b", s):
        return False
    return None


def spatial(job, a, model, proc, dev, root, ids, tv):
    rng = np.random.RandomState(P.SEED)
    ok = parsed = n = 0
    ex = []
    t0 = time.time()
    for i in ids:
        objs = []
        for o in ET.parse(root / "Annotations" / f"{i}.xml").getroot().iter("object"):
            bb = o.find("bndbox")
            cx = (float(bb.find("xmin").text) + float(bb.find("xmax").text)) / 2
            objs.append((o.find("name").text.strip(), cx))
        names = [x for x, _ in objs]
        pairs = [(p, q) for p in objs for q in objs if p[0] != q[0] and names.count(p[0]) == 1
                 and names.count(q[0]) == 1 and abs(p[1] - q[1]) >= 40]
        if not pairs:
            continue
        (an, ax), (bn, bx) = pairs[rng.randint(len(pairs))]
        ka = next((x for x in NAMES if x.lower() == an.lower()), an)
        kb = next((x for x in NAMES if x.lower() == bn.lower()), bn)
        img = Image.open(root / "JPEGImages" / f"{i}.jpg").convert("RGB")
        ans = ask(model, proc, img, f"Is the {SPOKEN.get(ka, ka)} to the left of the {SPOKEN.get(kb, kb)}? "
                  "Answer yes or no.", dev)
        y = parse_yes(ans)
        n += 1
        parsed += y is not None
        ok += (y is not None) and (y == (ax < bx))
        if len(ex) < 5:
            ex.append({"id": i, "a": ka, "b": kb, "a_left": bool(ax < bx), "ans": ans})
    pr = parsed / max(n, 1)
    job.extra(item=a.item, hf=a.hf, transformers=tv, questions=n, parse_rate=round(pr, 4), examples=ex,
              sec_per_question=round((time.time() - t0) / max(n, 1), 3))
    if pr < 0.9:
        job.finish(ok / max(n, 1), "fail", f"parse_rate {pr:.2f} < 0.9")
        return
    job.finish(ok / max(n, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--item", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--images", type=int, default=300)
    ap.add_argument("--task", default="count_exist", choices=["count_exist", "spatial"])
    ap.add_argument("--load-4bit", action="store_true")
    a = ap.parse_args()

    def body(job):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            import transformers
            model, proc = load_model(a.hf, dev, a.load_4bit)
        except Exception as e:     # noqa: BLE001
            job.extra(error=f"{type(e).__name__}: {str(e)[:300]}")
            job.finish(None, "blocked", "download_or_load")
            return
        root = P.FL36
        ids = [x for x in (root / "ImageSets" / "Main" / "test.txt").read_text().split() if x][:a.images]
        if a.task == "spatial":
            spatial(job, a, model, proc, dev, root, ids, transformers.__version__)
            return
        rng = np.random.RandomState(P.SEED)
        n_ok_c = n_ok_e = n_parse = n_q = 0
        counts, answers = [], []
        t0 = time.time()
        for k, i in enumerate(ids):
            objs = [o.find("name").text.strip() for o in ET.parse(root / "Annotations" / f"{i}.xml").getroot().iter("object")]
            present = sorted(set(objs), key=str.lower)
            absent = [n for n in NAMES if n.lower() not in {p.lower() for p in present}]
            img = Image.open(root / "JPEGImages" / f"{i}.jpg").convert("RGB")
            c = parse_count(ask(model, proc, img, "How many objects are in this image? Answer with a single number.", dev))
            counts.append(len(objs))
            n_parse += c is not None
            n_ok_c += c == len(objs)
            want = rng.rand() < 0.5 and present
            name = present[rng.randint(len(present))] if want else absent[rng.randint(len(absent))]
            key = next((n for n in NAMES if n.lower() == name.lower()), name)
            ans = ask(model, proc, img, f"Is there a {SPOKEN.get(key, key)} in this image? Answer yes or no.", dev)
            y = parse_yes(ans)
            n_parse += y is not None
            n_ok_e += (y is not None) and (y == bool(want))
            n_q += 2
            if k < 5:
                answers.append({"id": i, "count_gt": len(objs), "count_ans": c, "asked": key, "present": bool(want),
                                "ans": ans})
            if k % 50 == 0:
                print(f"{k}/{len(ids)} {(time.time() - t0) / 60:.1f} min", flush=True)
        n = len(ids)
        maj = Counter(counts).most_common(1)[0][1] / n
        parse_rate = n_parse / max(n_q, 1)
        job.extra(item=a.item, hf=a.hf, transformers=transformers.__version__, images=n,
                  count_acc=round(n_ok_c / n, 4), count_majority_baseline=round(maj, 4),
                  parse_rate=round(parse_rate, 4), sec_per_question=round((time.time() - t0) / max(n_q, 1), 3),
                  examples=answers)
        if parse_rate < 0.9:
            job.finish(n_ok_e / n, "fail", f"parse_rate {parse_rate:.2f} < 0.9")
            return
        job.finish(n_ok_e / n)

    P.run_guarded(lambda: P.Job(a.name, "VLM", "S-infer", "exist_acc_FL36" if a.task == "count_exist" else
                                "left_right_acc_FL36", baseline=0.5,
                                criteria={"metric_min": 0.55}), body)


if __name__ == "__main__":
    main()
