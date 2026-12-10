"""Data ordering and equation-file adaptation; supplied algorithms/evaluators stay intact."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

METHODS = ['HANDI','SINDy','WSINDy','PSE','PySR','EQL']
SCRIPT_NAMES = {'HANDI':'koopman_symbolic_Sep02.py','SINDy':'sindy_for_handi.py',
                'WSINDy':'wsindy_for_handi.py','PSE':'run_python_pse.py',
                'PySR':'pysr_for_handi.py','EQL':'eql_for_handi.py'}

def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()

def verify_sources(root):
    expected = json.loads((Path(root)/'source_hashes.json').read_text(encoding='utf-8'))
    for name,checksum in expected.items():
        if file_hash(Path(root)/name)!=checksum:
            raise RuntimeError(f'Supplied source file changed: {name}')
    return expected

def common_split(n,seed,val_fraction):
    order = np.arange(n)
    np.random.RandomState(seed).shuffle(order)
    count = max(1,int(n*val_fraction))
    if count>=n:
        raise ValueError('Need disjoint nonempty training and validation sets')
    return order[count:],order[:count]

def koopman_input_order(n,seed,train_idx,val_idx):
    # No RNG monkeypatch: reorder identical rows to compensate for default_rng.
    internal_order = np.arange(n)
    np.random.default_rng(seed).shuffle(internal_order)
    output_order = np.empty(n,dtype=int)
    output_order[internal_order[:len(val_idx)]] = val_idx
    output_order[internal_order[len(val_idx):]] = train_idx
    fraction = len(val_idx)/n  # Koopman rounds; the four baselines take floor.
    assert round(fraction*n)==len(val_idx)
    return output_order,fraction

def normalize_equations(source,destination,dim,method):
    """Expand CSE and primitive spellings into equations the unchanged tools accept."""
    import sympy as sp
    source,destination = Path(source),Path(destination)
    native_sidecar = None
    if source.suffix=='.json':
        payload = json.loads(source.read_text(encoding='utf-8'))
        if method=='HANDI' and 'executable_model' in payload:
            from seek_model_io import load_native_model,formal_equations
            load_native_model(payload,dim)  # Reject corrupt or unsupported graphs.
            native_sidecar = destination.with_suffix('.native.json')
            (destination.parent/'equations_display.txt').write_text('\n'.join(payload['equations'])+'\n',encoding='utf-8')
            records = formal_equations(payload)
        else:
            records = payload.get('equations')
        if not isinstance(records,list) or not all(isinstance(v,str) for v in records):
            raise ValueError('Equation JSON must contain a list of strings')
        text = '\n'.join(records)
    else:
        text = source.read_text(encoding='utf-8')
    symbols = {f'x{i}':sp.Symbol(f'x{i}') for i in range(1,dim+1)}
    custom_log,custom_sqrt = sp.Function('logabs'),sp.Function('sqrtabs')
    local = {**symbols,'t':sp.Symbol('t'),'sin':sp.sin,'cos':sp.cos,'tan':sp.tan,
             'tanh':sp.tanh,'sinh':sp.sinh,'cosh':sp.cosh,'exp':sp.exp,'log':sp.log,
             'sqrt':sp.sqrt,'abs':sp.Abs,'Abs':sp.Abs,'logabs':custom_log,'sqrtabs':custom_sqrt}
    definitions = {}
    equations = {}
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith('#')]
    bare_zero = any(re.match(r'dx0/dt\s*=',line) for line in lines)
    x_lhs_zero = any(re.match(r'x0_t\s*=',line) for line in lines)
    def parse_rhs(rhs):
        rhs = rhs.replace('^','**').replace('·','*').replace('−','-').strip().rstrip(';')
        rhs = re.sub(r'\b(?:np|numpy|math)\.', '', rhs)
        rhs = re.sub(r'\bx\((\d+)\)',r'x\1',rhs)
        rhs = re.sub(r'\bu(\d+)\b',lambda m:f'x{int(m[1])+1}',rhs)
        rhs = re.sub(r'\bx_\{?(\d+)\}?',lambda m:f'x{int(m[1])+1}',rhs)
        return sp.sympify(rhs,locals=local)
    for line in lines:
        if '=' not in line:
            raise ValueError(f'Malformed equation line: {line}')
        lhs,rhs = [part.strip() for part in line.split('=',1)]
        expr = parse_rhs(rhs)
        match = re.fullmatch(r'dx\((\d+)\)/dt',lhs)
        if match:
            index = int(match[1])-1
        elif (match:=re.fullmatch(r'dx(\d+)/dt',lhs)):
            index = int(match[1])-(0 if bare_zero else 1)
        elif (match:=re.fullmatch(r'u(\d+)_t',lhs)):
            index = int(match[1])
        elif (match:=re.fullmatch(r'x(\d+)_t',lhs)):
            index = int(match[1])-(0 if x_lhs_zero else 1)
        elif re.fullmatch(r's\d+',lhs):
            if sp.Symbol(lhs) in definitions:raise ValueError("Duplicate shared definition: "+lhs)
            definitions[sp.Symbol(lhs)] = expr
            continue
        else:
            raise ValueError(f'Unsupported equation LHS: {lhs}')
        if index not in range(dim) or index in equations:
            raise ValueError(f'Duplicate or out-of-range equation: {lhs}')
        equations[index] = expr
    if set(equations)!=set(range(dim)):
        raise ValueError(f'Missing equation dimensions: {sorted(set(range(dim))-set(equations))}')
    expanded_defs = {}
    def expand(expr,stack=()):
        replacements = {}
        for symbol in expr.free_symbols & definitions.keys():
            if symbol in stack:
                raise ValueError('Cyclic shared definitions')
            if symbol not in expanded_defs:
                expanded_defs[symbol] = expand(definitions[symbol],stack+(symbol,))
            replacements[symbol] = expanded_defs[symbol]
        return expr.xreplace(replacements)
    rendered = []
    eps = sp.Float('1e-8')
    for index in range(dim):
        expr = expand(equations[index])
        expr = expr.replace(lambda e:e.func==custom_log,
                            lambda e:sp.log(sp.sqrt(e.args[0]**2+eps)+sp.Float('0.0001')))
        expr = expr.replace(lambda e:e.func==custom_sqrt,
                            lambda e:sp.sqrt(sp.sqrt(e.args[0]**2+eps)+eps))
        if method=='HANDI':
            # The source Term.eval implements abs as a smooth primitive.
            expr = expr.replace(lambda e:e.func==sp.Abs,lambda e:sp.sqrt(e.args[0]**2+eps))
        unknown = expr.free_symbols-(set(symbols.values())|{local['t']})
        if unknown:
            raise ValueError(f'Unknown symbols after equation adaptation: {unknown}')
        allowed = {sp.sin,sp.cos,sp.tan,sp.tanh,sp.sinh,sp.cosh,sp.exp,sp.log,sp.Abs}
        if any(node.func not in allowed for node in expr.atoms(sp.Function)):
            raise ValueError(f'Unsupported exported function: {expr}')
        rhs = re.sub(r'\bx(\d+)\b',lambda m:f'x({m[1]})',sp.sstr(expr))
        rendered.append(f'dx({index+1})/dt = {rhs}')
    destination.write_text('\n'.join(rendered)+'\n',encoding='utf-8')
    if native_sidecar is not None:
        native_sidecar.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return {'source':str(source),'source_sha256':file_hash(source),
            'normalized_sha256':file_hash(destination),'expanded_shared_definitions':len(definitions),
            'smooth_koopman_abs':method=='HANDI','custom_primitive_eps':1e-8,
            'evaluation_variant':'native_dag_float64' if native_sidecar else 'legacy_display_equations',
            'evaluation_file':native_sidecar.name if native_sidecar else destination.name,
            'native_sha256':file_hash(native_sidecar) if native_sidecar else None}


def evaluation_equation_file(folder,method):
    folder = Path(folder)
    if method=='HANDI':
        path = folder/'equations_eval.native.json'
        if not path.is_file():
            raise ValueError('New SEEK runs require a complete native graph; rounded legacy fallback is forbidden')
        return path
    return folder/'equations_eval.txt'
