"""Strict shared ODE numbering and expression validation (no zero filling).

One-based: dx(1)/dt, dx1/dt, x1_t and RHS x1 or x(1).
Explicit legacy zero-based: dx0/dt..., x0_t..., u0_t..., RHS u0 or x[0].
An index-zero LHS is required to opt a bare/x_t family into legacy numbering.
"""
from pathlib import Path
import ast,json,re
import numpy as np

FUNCTIONS={'sin','cos','tan','tanh','sinh','cosh','exp','log','sqrt','abs','Abs','power','logabs','sqrtabs'}
LHS=re.compile(r'(?:(dx)\(\s*(\d+)\s*\)/dt|(dx)(\d+)/dt|(x)(\d+)_t|(u)(\d+)_t)')

def normalize_equation_expression(equation):
    s=equation.strip().rstrip(';').replace('·','*').replace('−','-').replace('^','**')
    s=re.sub(r'\b(?:np|numpy|math)\.','',s)
    def one(m):
        n=int(m[1])
        if n<1:raise ValueError('RHS xN and x(N) are one-based; use u0 or x[0] for an explicit zero-based state')
        return f'x[{n-1}]'
    s=re.sub(r'\bx\(\s*(\d+)\s*\)',one,s)
    s=re.sub(r'\bx(\d+)\b',one,s)
    return re.sub(r'\bu(\d+)\b',lambda m:f'x[{int(m[1])}]',s)

def validate_expression(s,dimension):
    try:tree=ast.parse(s,mode='eval')
    except SyntaxError as e:raise ValueError(f'Invalid equation expression: {s!r}') from e
    allowed=(ast.Expression,ast.BinOp,ast.UnaryOp,ast.Call,ast.Name,ast.Load,ast.Subscript,ast.Constant,
             ast.Add,ast.Sub,ast.Mult,ast.Div,ast.Pow,ast.USub,ast.UAdd,ast.Mod)
    parents={child:parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    for node in ast.walk(tree):
        if not isinstance(node,allowed):raise ValueError(f'Unsupported expression syntax: {type(node).__name__}')
        if isinstance(node,ast.Name) and node.id not in FUNCTIONS|{'x','t','pi'}:raise ValueError(f'Unknown symbol: {node.id}')
        if isinstance(node,ast.Name):
            parent=parents.get(node)
            if node.id=='x' and not (isinstance(parent,ast.Subscript) and parent.value is node):raise ValueError('State must have an explicit index')
            if node.id in FUNCTIONS and not (isinstance(parent,ast.Call) and parent.func is node):raise ValueError('Function must be called')
        if isinstance(node,ast.Call):
            if not isinstance(node.func,ast.Name) or node.func.id not in FUNCTIONS or node.keywords:raise ValueError('Unsupported function call')
            if len(node.args)!=(2 if node.func.id=='power' else 1):raise ValueError('Incorrect function argument count')
        if isinstance(node,ast.Subscript):
            i=node.slice
            if not isinstance(node.value,ast.Name) or node.value.id!='x' or not isinstance(i,ast.Constant) or type(i.value) is not int or not 0<=i.value<dimension:
                raise ValueError(f'State index outside 0..{dimension-1}')
        if isinstance(node,ast.Constant) and (type(node.value) not in (int,float) or not np.isfinite(node.value)):raise ValueError('Expected finite numerical constant')
    return compile(tree,'<validated ODE>','eval')

def parse_and_prepare_equations(path,dimension):
    path=Path(path)
    if not isinstance(dimension,int) or isinstance(dimension,bool) or dimension<1:raise ValueError('Dimension must be a positive integer')
    content=path.read_text(encoding='utf-8-sig')
    if path.suffix.lower()=='.json':
        payload=json.loads(content)
        if isinstance(payload,dict) and 'executable_model' in payload:
            from seek_model_io import load_native_model
            return load_native_model(payload,dimension)
        records=payload.get('equations') if isinstance(payload,dict) else None
        if not isinstance(records,list) or not all(isinstance(s,str) for s in records):raise ValueError(f'{path}: expected equations string list')
        content='\n'.join(records)
    records=[]
    for line_number,line in enumerate(content.splitlines(),1):
        s=line.split('#',1)[0].strip()
        if not s:continue
        if '=' not in s:raise ValueError(f'{path}:{line_number}: expected complete lhs = rhs equation')
        lhs,rhs=s.split('=',1);m=LHS.fullmatch(lhs.strip())
        if not m or not rhs.strip():raise ValueError(f'{path}:{line_number}: unsupported or empty equation: {s}')
        groups=m.groups();family=next(i for i in range(0,8,2) if groups[i] is not None)//2
        index=int(groups[2*family+1]);records.append((family,index,rhs,line_number))
    legacy={f:any(f==family and i==0 for family,i,r,n in records) for f in (1,2)}
    equations={}
    for family,index,rhs,line in records:
        offset=0 if family==3 or (family in legacy and legacy[family]) else 1
        target=index-offset
        if not 0<=target<dimension:raise ValueError(f'{path}:{line}: out-of-range equation index {index}')
        if target in equations:raise ValueError(f'{path}:{line}: duplicate equation for state {target+1}')
        expr=normalize_equation_expression(rhs)
        try:validate_expression(expr,dimension)
        except ValueError as e:raise ValueError(f'{path}:{line}: {e}') from e
        equations[target]=expr
    missing=[i+1 for i in range(dimension) if i not in equations]
    if missing:raise ValueError(f'{path}: missing equation dimensions {missing}; incomplete systems are rejected')
    return [equations[i] for i in range(dimension)]

def create_learned_model(equations):
    from seek_model_io import NativeModel
    if isinstance(equations,NativeModel):
        return equations
    compiled=[validate_expression(s,len(equations)) for s in equations]
    namespace={n:getattr(np,n) for n in ['sin','cos','tan','tanh','sinh','cosh','exp','log','sqrt','power']}
    namespace.update(abs=np.abs,Abs=np.abs,pi=np.pi,
        logabs=lambda x:np.log(np.sqrt(x*x+1e-8)+1e-4),sqrtabs=lambda x:np.sqrt(np.sqrt(x*x+1e-8)+1e-8))
    def model(t,x):
        if np.asarray(x).shape!=(len(equations),):raise ValueError('State dimension differs from the equation system')
        values=[]
        for code in compiled:
            try:value=eval(code,{'__builtins__':{}},{**namespace,'t':t,'x':x})
            except (ArithmeticError,FloatingPointError):value=np.nan
            if np.ndim(value)!=0:raise ValueError('Equation must return a scalar derivative')
            values.append(float(value) if np.isfinite(value) else np.nan)
        return np.asarray(values,dtype=float)
    return model
