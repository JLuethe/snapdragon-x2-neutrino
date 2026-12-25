"""Cold session reload test using different raw completion prompts."""

import json

from run import HTP, Ghost

if __name__ == "__main__":
    for country, city in [("Japan", "Tokyo"), ("France", "Paris")]:
        with HTP(1760) as s:
            m = Ghost(s)
            prompt = f"The capital of {country} is"
            ids = m.tok.encode(prompt, add_special_tokens=False).ids
            out, stats, _ = m.generate(ids, 1)
            text = m.tok.decode(out)
            print(
                json.dumps(
                    {
                        "prompt_text": prompt,
                        "text": text,
                        "ids": out,
                        "open_ms": s.open_ms,
                        **stats,
                    }
                ),
                flush=True,
            )
            if text.strip() != city:
                raise ValueError((city, text))
