"""Conservative bilingual task dispatch. No expected answers or category input."""
import json
import re
from decimal import Decimal, localcontext

MODEL = "qwen2.5:1.5b"


def dispatch(prompt):
    """Return (engine, answer or None). Only full, unambiguous supported requests match."""
    if not isinstance(prompt, str) or len(prompt) > 4096:
        return MODEL, None
    s = prompt.strip()
    m = re.fullmatch(r"(?:Calculate|Calcula|Calcule)\s+(-?\d{1,8})\s*([+*×−-])\s*(-?\d{1,8})[.?]?", s, re.I)
    if m:
        a, op, b = m.groups()
        a, b = int(a), int(b)
        return "deterministic", str(a+b if op == "+" else a*b if op in ("*", "×") else a-b)
    m = re.fullmatch(r"(?:What is|Quanto é|Calcula|Calcule)\s+(\d{1,6}(?:[.,]\d{1,3})?)%\s+(?:of|de)\s+(\d{1,8}(?:[.,]\d{1,3})?)[.?]?", s, re.I)
    if m:
        with localcontext() as ctx:
            ctx.prec = 32
            a, b = (Decimal(x.replace(",", ".")) for x in m.groups())
            value = a*b/100
            text = format(value, "f")
            return "deterministic", text.rstrip("0").rstrip(".") if "." in text else text
    m = re.fullmatch(r"(?:Uppercase|Convert to uppercase|Converte para maiúsculas|Converta para maiúsculas)\s+\"([^\"\r\n]{1,160})\"[.]?", s, re.I)
    if m:
        return "deterministic", m.group(1).upper()
    m = re.fullmatch(r"(?:Lowercase|Convert to lowercase|Converte para minúsculas|Converta para minúsculas)\s+\"([^\"\r\n]{1,160})\"[.]?", s, re.I)
    if m:
        return "deterministic", m.group(1).lower()
    m = re.fullmatch(r"(?:Extract field|Extrai o campo|Extraia o campo)\s+\"([a-zA-Z_][a-zA-Z_0-9]{0,39})\"\s+(?:from|de)\s+(\{[^\r\n]*\})[.]?", s, re.I)
    if m:
        def unique_object(pairs):
            obj = {}
            for k, v in pairs:
                if k in obj:
                    raise ValueError("Duplicate key")
                obj[k] = v
            return obj
        try:
            record = json.loads(m.group(2), object_pairs_hook=unique_object)
        except (ValueError, RecursionError):
            return MODEL, None
        if isinstance(record, dict) and all(isinstance(v, str) for v in record.values()):
            return "deterministic", record.get(m.group(1), "UNKNOWN")
    return MODEL, None
