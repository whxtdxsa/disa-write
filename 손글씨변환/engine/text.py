"""Which part of a text the model writes and which part is put together from the user's own strokes."""
import re, unicodedata
import base
import report as R
import report_page as P

SUB, SUP = dict(zip('₀₁₂₃₄₅₆₇₈₉₊₋', '0123456789+-')), dict(zip('⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ', '0123456789+-n'))
SAME = {'−': '-', '–': '-', '—': '-', '⋅': '·', '∙': '·', '•': '·', '′': "'", '’': "'", '‘': "'", '“': '"', '”': '"', '∼': '~', '〜': '~', '～': '~', '≃': '≈', '∗': '×', '\u00a0': ' ', '\u3000': ' ',
        '\u200b': '', '\ufeff': '', 'ϵ': 'ε', '𝜖': 'ε', '（': '(', '）': ')', '，': ',', 'µ': 'μ', '∕': '/'}
P.CIRC = '①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳'
have = lambda c: c in P.T or c in ".,·:'≈°%→" or c in P.CIRC
FORM = r"[A-Za-z0-9Α-Ωα-ω=+\-×/.,'≈~√()_^<>°%:·]"


def plain(t):
    """One spelling for each symbol; circled numbers and small numbers are kept."""
    out = []
    for c in t:
        c = SAME.get(c, c)
        keep = c in SUB or c in SUP or c in P.CIRC or not c or '가' <= c <= '힣'
        out.append(c if keep else SAME.get(unicodedata.normalize('NFKC', c), unicodedata.normalize('NFKC', c)))
    return re.sub(r'[ \t]+', ' ', unicodedata.normalize('NFC', ''.join(out))).strip()


def small(t):
    """H₂ -> H_2, 10⁻³ -> 10^-3"""
    t = re.sub('[' + ''.join(SUB) + ']+', lambda m: '_' + SUB[m[0]] if len(m[0]) == 1 else '_<' + ''.join(SUB[c] for c in m[0]) + '>', t)
    return re.sub('[' + ''.join(SUP) + ']+', lambda m: '^' + ''.join(SUP[c] for c in m[0]) if 'ⁿ' not in m[0] else '^<' + ''.join(SUP[c] for c in m[0]) + '>', t)


def mark(text):
    """Puts {...} around numbers, units and formulas. Text that already has braces is left alone."""
    if '{' in text:
        return text
    text = small(plain(text))
    text = re.sub(r'(?<=[A-Za-z0-9)\'α-ω]) ?([=≈×]|(?<= )[+\-/](?= )) ?(?=[A-Za-z0-9(α-ωΔ√\-])', r'\1', text)
    text = re.sub(r'(?<![\d.])(\d+), (?=\d+(?![\d.]))', r'\1,', text)                 # 4, 6, 8, 10 kV
    text = re.sub(r'(?<=\d) (?=(?:[kmcnμMG]?(?:V|m|g|A|N|J|W|F|C|L|K|s|Pa|Hz|T|Ω|M|mol)|°C|%)(?:[/^]|(?![A-Za-z])))', '', text)

    def one(m):
        t = m[0]
        head = tail = ''
        while t and (t[0] in ',.:/~+=' or t[0] in '()' and (t.count('(') != t.count(')') or t == '()')):
            head, t = head + t[0], t[1:]
        while t and t[-1] in '(:' or t and t[-1] == ')' and t.count(')') > t.count('('):
            tail, t = t[-1] + tail, t[:-1]
        if not re.search(r"[0-9=^_≈×√Α-Ωα-ω]|[A-Za-z]/[A-Za-z]", t) or re.fullmatch(r'[A-Za-z]+', t):
            return m[0]
        if re.fullmatch(r'(?:[A-Z][a-z]?(?:_\d|_<\d+>)?)+\^(?:\d?[+\-]|<\d?[+\-]>)', t):
            return m[0]                                          # Fe²⁺
        if '=' not in t and not all(have(c) for c in re.sub(r'[_^<>]', '', t)) and re.search(r'[A-Z]', t) and re.search('_', t):
            return m[0]                                          # H₂SO₄: the model writes chemical formulas in one go
        return head + '{' + t + '}' + tail
    text = re.sub(FORM + '+', one, text)
    text = re.sub(r'·(?![^{]*\})', '{·}', text)
    text = re.sub('([①-⑳]+)(?![^{]*\\})', r'{\1}', text)
    text = re.sub(r'(^|(?<=[ }]))([().,:\'·]+)(?=[ {]|$)', r'{\2}', text)   # lone brackets and commas are strokes too
    text = re.sub(r'\}([.,:])(?=\s|$)', r'\1}', text)            # a full stop belongs to the number before it
    text = re.sub(r'(?<!\{)\b([A-Z][A-Za-z0-9_^+\-<>()]*[_^][A-Za-z0-9_^+\-<>()]*)(?![^{]*\})', lambda m: back(m[1]), text)
    return re.sub(r'\s*→\s*(?![^{]*\})', ' {→} ', text)            # room for the user's arrow


def back(t):
    """_2 -> ₂ for the model, which has learned these characters."""
    up, dn = {v: k for k, v in SUP.items()}, {v: k for k, v in SUB.items()}
    t = re.sub(r'_<?([0-9+\-]+)>?', lambda m: ''.join(dn[c] for c in m[1]) if '<' in m[0] else dn[m[1][0]] + m[1][1:], t)
    return re.sub(r'\^<?([0-9+\-]+)>?', lambda m: ''.join(up[c] for c in m[1]), t)


def symbols(formula):
    """Letters of a formula without strokes: the model writes them one by one."""
    return {c for c in unknown(formula) if c.isascii() and c.isalpha()}


def unknown(formula):
    return {c for c in re.sub(r'\[|\]|//|[_^<> →]', '', formula) if not have(c)}


def formulas(t):
    return re.findall(r'\{([^}]*)\}', t)


# ---------------------------------------------------------------- formulas on their own line: [a//b], √<x>, _x, _<ab>, ^2
def equation(t):
    out, k, buf = P.Box(), 0, ''

    def close(k, a, b):
        n = 0
        for j in range(k, len(t)):
            n += (t[j] == a) - (t[j] == b)
            if n == 0:
                return j
        raise ValueError(f'괄호가 맞지 않는 수식: {t}')

    def push(b, gap=2.):
        nonlocal out
        out.add(b, out.w + (gap if out.w else 0))
        out.w += b.w + (gap if out.w else 0)

    def flush():
        nonlocal buf
        if buf.strip():
            lead = 1.2 if buf[0] in '_^' else 2.
            push(P.row(buf.strip(), gap=2), lead)
        buf = ''
    while k < len(t):
        if t[k] == '[':
            j = close(k, '[', ']')
            body, n, cut = t[k + 1:j], 0, None
            for i in range(len(body) - 1):
                n += (body[i] == '[') - (body[i] == ']')
                if n == 0 and body[i:i + 2] == '//':
                    cut = i
                    break
            if cut is None:
                raise ValueError(f'분수는 [위//아래]로 적습니다: {t}')
            flush()
            push(P.frac(equation(body[:cut]), equation(body[cut + 2:])))
            k = j + 1
        elif t.startswith('√<', k):
            j = close(k + 1, '<', '>')
            flush()
            push(root(equation(t[k + 2:j])))
            k = j + 1
        elif t[k] == '→':                                       # the user draws arrows
            flush()
            push(P.Box(w=40.))
            k += 1
        elif t.startswith('  ', k):
            flush()
            push(P.Box(w=16.))
            k += len(t[k:]) - len(t[k:].lstrip())
        else:
            buf += t[k]
            k += 1
    flush()
    return out


def root(b):
    top, low, r = b.top - 2.5, b.bottom, P.rng
    import numpy as np
    line = np.array([[0, low - 4.5], [1.6, low - 5.6], [4.2, low + .4], [7.4, top + r.uniform(-.3, .3)]])
    bar, lw = P.wob((7.4, top), (b.w + 11, top + r.uniform(-.5, .3)), .2)
    return P.Box([(np.vstack([line, bar[1:]]), 1.)], b.w + 12).add(b, 9.4)
