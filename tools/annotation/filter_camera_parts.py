"""Drop agreed camera-part boxes that a CLIP model reads as another glasses part.

The 2026-12-05 audit of the two-detector agreement found that wrong boxes were mostly nose pads,
temple blocks, printed logos and lens or eye areas. Each kept box is cut out with context
(--context times its size), and CLIP compares it with one camera prompt set and one prompt set per
wrong kind. A box stays when the camera prompts win.
The result is still an automatic estimate. It is written as unreviewed.
Input:  --agreed DIR/agreed.jsonl (tools.annotation.agree_camera_parts), --metadata, --proposals
Output: --out DIR with filtered.jsonl and sheets/*.jpg (private, faces)
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

PROMPTS = {
    'camera': ['a close-up photo of a tiny round camera lens built into a glasses frame',
               'a close-up photo of a small camera on smart glasses', 'a small black circular lens on eyeglasses'],
    'nose_pad': ['a close-up photo of a clear plastic nose pad of eyeglasses'],
    'temple': ['a close-up photo of the plain side arm of eyeglasses', 'a close-up photo of a glasses hinge'],
    'logo': ['a close-up photo of a printed brand logo text on glasses'],
    'lens_or_eye': ['a close-up photo of a human eye behind a glasses lens', 'a close-up photo of a tinted sunglasses lens'],
    'skin_or_hair': ['a close-up photo of skin', 'a close-up photo of hair'],
}


def features(output):
    """transformers 5 returns an output object whose pooler_output holds the projected embedding."""
    return output if torch.is_tensor(output) else output.pooler_output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--agreed', required=True)
    parser.add_argument('--proposals', required=True)
    parser.add_argument('--metadata', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--clip', default='openai/clip-vit-large-patch14')
    parser.add_argument('--context', type=float, default=2.5)
    parser.add_argument('--sheet-images', type=int, default=64)
    args = parser.parse_args()
    from transformers import CLIPModel, CLIPProcessor
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CLIPModel.from_pretrained(args.clip).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.clip)
    kinds, texts = zip(*[(k, t) for k, ts in PROMPTS.items() for t in ts])
    with torch.no_grad():
        t = features(model.get_text_features(**processor(text=list(texts), return_tensors='pt', padding=True).to(device)))
        t = t / t.norm(dim=-1, keepdim=True)
    paths = {r['sample_id']: r['path'] for r in json.loads(Path(args.metadata).read_text())['rows']}
    crops = {}
    for line in Path(args.proposals).read_text().splitlines():
        r = json.loads(line)
        crops[r['sample_id']] = (r['crop_in_original'], r['crop_scale'])
    out = Path(args.out)
    (out / 'sheets').mkdir(parents=True, exist_ok=False)
    rows, tiles = [], []
    for n, line in enumerate(Path(args.agreed).read_text().splitlines()):
        r = json.loads(line)
        image = Image.open(paths[r['sample_id']]).convert('RGB')
        for b in r['boxes']:
            x0, y0, x1, y1 = b['box_in_original']
            cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * args.context / 2
            patch = image.crop((int(cx - s), int(cy - s), int(cx + s), int(cy + s)))
            with torch.no_grad():
                v = features(model.get_image_features(**processor(images=patch, return_tensors='pt').to(device)))
                v = v / v.norm(dim=-1, keepdim=True)
                p = (100 * v @ t.T).softmax(-1)[0].tolist()
            by_kind = {}
            for k, score in zip(kinds, p):
                by_kind[k] = by_kind.get(k, 0) + score
            b['clip_kind_probabilities'] = by_kind
            b['clip_kind'] = max(by_kind, key=by_kind.get)
        kept = [b for b in r['boxes'] if b['clip_kind'] == 'camera']
        rows.append(dict(r, boxes=kept, dropped=[b for b in r['boxes'] if b['clip_kind'] != 'camera'],
                         truth='automatic estimate (agreement + CLIP filter), not reviewed'))
        cb, f = crops[r['sample_id']]
        crop = image.crop(cb)
        crop = crop.resize((round(crop.size[0] * f), round(crop.size[1] * f)))
        draw = ImageDraw.Draw(crop)
        for b in r['boxes']:
            c = b['crop_box']
            draw.rectangle([c[0] - 4, c[1] - 4, c[2] + 4, c[3] + 4], outline='lime' if b['clip_kind'] == 'camera' else 'red', width=3)
        draw.text((6, 6), f'{n:03d}', fill='yellow')
        if n < args.sheet_images:
            tiles.append(crop)
    (out / 'filtered.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    W = 600
    for s in range(0, len(tiles), 8):
        part = [t.resize((W, round(t.size[1] * W / t.size[0]))) for t in tiles[s:s + 8]]
        H = max(t.size[1] for t in part)
        sheet = Image.new('RGB', (W * 2, H * 4), 'white')
        for i, t in enumerate(part):
            sheet.paste(t, ((i % 2) * W, (i // 2) * H))
        sheet.save(out / 'sheets' / f'sheet-{s:03d}.jpg', quality=90)
    print(json.dumps(dict(images=len(rows), with_kept_box=sum(bool(r['boxes']) for r in rows),
                          kept=sum(len(r['boxes']) for r in rows), dropped=sum(len(r['dropped']) for r in rows))))


if __name__ == '__main__':
    main()
