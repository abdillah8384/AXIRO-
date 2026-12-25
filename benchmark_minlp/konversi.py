"""Ubah model Pyomo menjadi skrip AXIRO dan berkas .nl. Pemakaian: konversi.py <nama> <folder>"""
import sys,importlib,signal,json,inspect
import pyomo.environ as pyo
from pyomo.core.expr import numeric_expr as N
from pyomo.core.expr.visitor import identify_variables
signal.alarm(100)
name,out=sys.argv[1:3]; src,x=name.split(':'); ref=None
if src=='mindtpy':
    mod=importlib.import_module('pyomo.contrib.mindtpy.tests.'+x)
    cls=[c for _,c in inspect.getmembers(mod,inspect.isclass) if c.__module__==mod.__name__ and issubclass(c,pyo.ConcreteModel)][-1]
    m=cls(); ref=getattr(m,'optimal_value',None)
else:
    pk,f=x.split('.'); m=getattr(importlib.import_module('gdplib.'+pk),f)()
    if hasattr(m,'is_constructed') and not m.is_constructed(): m=m.create_instance()
    pyo.TransformationFactory('core.logical_to_linear').apply_to(m); pyo.TransformationFactory('gdp.bigm').apply_to(m)
V={}; cons=[]; obj=None
for c in m.component_data_objects(pyo.Constraint,active=True,descend_into=True): cons.append(c)
obj=next(m.component_data_objects(pyo.Objective,active=True,descend_into=True))
nl=0
for e in [obj.expr]+[c.body for c in cons]:
    if hasattr(e,'polynomial_degree') and e.polynomial_degree() not in (0,1): nl+=1
    for v in identify_variables(e,include_fixed=False): V.setdefault(id(v),(len(V),v))
def num(v): v=float(v); s=f'{v:.17g}'; return s if v>=0 else f'({s})'
def tx(e):
    if isinstance(e,(int,float)): return num(e)
    if e.is_expression_type():
        if isinstance(e,N.SumExpression): return '('+' + '.join(tx(a) for a in e.args)+')'
        if isinstance(e,N.NegationExpression): return '(-1*'+tx(e.args[0])+')'
        if isinstance(e,N.MonomialTermExpression) or isinstance(e,N.ProductExpression): return '('+tx(e.args[0])+'*'+tx(e.args[1])+')'
        if isinstance(e,N.DivisionExpression): return '('+tx(e.args[0])+'/'+tx(e.args[1])+')'
        if isinstance(e,N.PowExpression): return '('+tx(e.args[0])+'^'+tx(e.args[1])+')'
        if isinstance(e,N.UnaryFunctionExpression): return e.getname()+'('+tx(e.args[0])+')'
        if isinstance(e,N.AbsExpression): return 'abs('+tx(e.args[0])+')'
        if hasattr(e,'expr'): return tx(e.expr)
        raise TypeError(type(e))
    if e.is_fixed() or not e.is_potentially_variable(): return num(pyo.value(e))
    return f'v{V[id(e)][0]}'
L=['model S']
for i,v in V.values():
    l,h=v.bounds
    if v.is_binary(): L.append(f'    var v{i} binary'); continue
    b=f' in {num(l)}..{num(h)}' if l is not None and h is not None else f' >= {num(l)}' if l is not None else f' <= {num(h)}' if h is not None else ''
    L.append(f'    var v{i}{" integer" if v.is_integer() else ""}{b}')
L.append(f'    {"min" if obj.sense==pyo.minimize else "max"} {tx(obj.expr)}')
for c in cons:
    if c.body.is_fixed() if hasattr(c.body,'is_fixed') else True: continue
    b=tx(c.body)
    if c.equality: L.append(f'    {b} == {num(pyo.value(c.upper))}'); continue
    if c.has_ub(): L.append(f'    {b} <= {num(pyo.value(c.upper))}')
    if c.has_lb(): L.append(f'    {b} >= {num(pyo.value(c.lower))}')
L.append('end\n')
f=f'{out}/{x}'; open(f+'.axr','w').write('\n'.join(L))
m.write(f+'.nl',format='nl')
vs=[v for _,v in V.values()]
print(json.dumps(dict(nama=x,asal=src,var=len(vs),bulat=sum(v.is_binary() or v.is_integer() for v in vs),baris=len(cons),nl=nl,bebas=sum(None in v.bounds for v in vs),acuan=ref,arah='min' if obj.sense==pyo.minimize else 'max')))
