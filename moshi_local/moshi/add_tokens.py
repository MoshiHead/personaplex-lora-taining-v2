"""
One-time offline script: appends <ref_start>, <ref_end>, <lookup> to an
existing sentencepiece .model file as CONTROL pieces (never produced by
normal text segmentation/encode of arbitrary strings — only reachable via
explicit id, e.g. tokenizer.piece_to_id("<ref_start>")). This matters:
our training code never calls tokenizer.encode("<ref_start>") — it looks
up the id directly — so CONTROL is the right type, not USER_DEFINED
(which participates in ordinary string matching and could otherwise
collide with someone's transcript literally containing that substring).

Run once, produces a new .model file. Point --tokenizer at the new file.
"""
import argparse
import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as spm_pb2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-model", required=True, help="path to existing tokenizer .model")
    ap.add_argument("--out-model", required=True, help="path to write the new .model")
    ap.add_argument("--tokens", nargs="+", default=["<ref_start>", "<ref_end>", "<lookup>"])
    args = ap.parse_args()

    m = spm_pb2.ModelProto()
    with open(args.in_model, "rb") as f:
        m.ParseFromString(f.read())

    existing = {p.piece for p in m.pieces}
    before_size = len(m.pieces)

    for tok in args.tokens:
        if tok in existing:
            raise ValueError(
                f"{tok!r} already present in vocab (id would collide) — "
                f"pick a different token string or confirm this is intentional."
            )
        new_piece = spm_pb2.ModelProto.SentencePiece()
        new_piece.piece = tok
        new_piece.score = 0.0
        new_piece.type = spm_pb2.ModelProto.SentencePiece.CONTROL
        m.pieces.append(new_piece)

    with open(args.out_model, "wb") as f:
        f.write(m.SerializeToString())

    # verify: reload with the real spm library, confirm contiguous ids at the end
    sp = spm.SentencePieceProcessor(model_file=args.out_model)
    print(f"before: {before_size} pieces, after: {sp.GetPieceSize()} pieces")
    for i, tok in enumerate(args.tokens):
        tid = sp.piece_to_id(tok)
        expected = before_size + i
        status = "OK" if tid == expected else "MISMATCH"
        print(f"  {tok!r} -> id {tid} (expected {expected}) [{status}]")
        assert tid == expected, (
            "Ids did not land contiguously at the end — do not proceed to "
            "training with this model file, add_special_tokens_and_resize "
            "will assert on this."
        )


if __name__ == "__main__":
    main()