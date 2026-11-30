"""Offline named-class/property index for RDF/XML OWL (no reasoner or network)."""
from collections import defaultdict, Counter
from pathlib import Path
import hashlib, json, re, xml.etree.ElementTree as ET
RDF='{http://www.w3.org/1999/02/22-rdf-syntax-ns#}'
RDFS='{http://www.w3.org/2000/01/rdf-schema#}'
OWL='{http://www.w3.org/2002/07/owl#}'
SKOS='{http://www.w3.org/2004/02/skos/core#}'
XML_LANG='{http://www.w3.org/XML/1998/namespace}lang'
O='http://www.w3.org/2002/07/owl#'

def norm(s):return re.sub(r'[^a-z0-9]+',' ',s.casefold()).strip()

def build_index(path):
    classes={}; properties={}; anonymous=0
    context=ET.iterparse(path,events=('start','end'));_,root=next(context);depth=1
    for event,el in context:
        if event=='start':depth+=1;continue
        if depth==2:
            iri=el.get(RDF+'about');types={c.get(RDF+'resource') for c in el.findall(RDF+'type')}
            category='class' if el.tag==OWL+'Class' or O+'Class' in types else 'object_property' if el.tag==OWL+'ObjectProperty' or O+'ObjectProperty' in types else 'datatype_property' if el.tag==OWL+'DatatypeProperty' or O+'DatatypeProperty' in types else None
            if category and iri:
                table=classes if category=='class' else properties
                row=table.setdefault(iri,{'iri':iri,'kind':category,'labels':[],'aliases':[],'parents':[],'equivalent':[],'domains':[],'ranges':[],'definitions':[],'deprecated':False})
                for child in el:
                    tag=child.tag; resource=child.get(RDF+'resource');txt=(child.text or '').strip()
                    target=({RDFS+'label':'labels',SKOS+'prefLabel':'labels',SKOS+'altLabel':'aliases',SKOS+'definition':'definitions','{http://purl.obolibrary.org/obo/}IAO_0000115':'definitions',RDFS+'comment':'definitions',RDFS+'subClassOf':'parents',RDFS+'subPropertyOf':'parents',OWL+'equivalentClass':'equivalent',OWL+'equivalentProperty':'equivalent',RDFS+'domain':'domains',RDFS+'range':'ranges'}.get(tag))
                    if tag.endswith(('hasExactSynonym','hasRelatedSynonym','hasBroadSynonym','hasNarrowSynonym')): target='aliases'
                    if tag==OWL+'deprecated' and txt.lower() in ('true','1'):row['deprecated']=True
                    if target:
                        value=resource if target in ('parents','equivalent','domains','ranges') else txt
                        if value and target in ('labels','aliases','definitions'):
                            annotation={'text':value,'lang':child.get(XML_LANG,el.get(XML_LANG,root.get(XML_LANG,'und'))).lower()}
                            entries=row.setdefault('annotations',{}).setdefault(target,[])
                            if annotation not in entries:entries.append(annotation)
                        if value and value not in row[target]:row[target].append(value)
                        elif not value and target in ('parents','equivalent','domains','ranges'):anonymous+=1
            root.remove(el);el.clear()
        depth-=1
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return {'source':Path(path).name,'sha256':h.hexdigest(),'classes':classes,'properties':properties,'anonymous_axioms_not_indexed':anonymous,'policy':'asserted named axioms only; no OWL entailment'}

class HierarchyIndex:
    def __init__(self,data):
        self.data=data;self.classes=data['classes'];self.labels=defaultdict(set)
        for iri,row in self.classes.items():
            if row['deprecated']:continue
            for label in row['labels']+row['aliases']:
                if norm(label):self.labels[norm(label)].add(iri)
    @classmethod
    def load(cls,path):return cls(json.loads(Path(path).read_text(encoding="utf-8")))
    def ancestors(self,iri):
        seen=set();stack=list(self.classes.get(iri,{}).get('parents',[]))
        while stack:
            p=stack.pop()
            if p in seen or p==iri:continue
            seen.add(p);stack.extend(self.classes.get(p,{}).get('parents',[]))
        return sorted(seen)
    def lookup(self,term):
        ids=sorted(self.labels.get(norm(term),[]))
        if not ids:
            words=set(norm(term).split()); ranked=[]
            for label,iris in self.labels.items():
                overlap=words & set(label.split())
                if overlap:ranked.append((len(overlap)/len(words|set(label.split())),label,iris))
            ids=sorted({i for _,_,iris in sorted(ranked,key=lambda x:(-x[0],x[1]))[:5] for i in iris})[:20]
            status='lexical_candidates' if ids else 'unmapped_not_confirmed_gap'
        else:status='unique_label_candidate' if len(ids)==1 else 'ambiguous_label_candidates'
        return {'term':term,'status':status,'candidates':[{'iri':i,'labels':self.classes[i]['labels'],'parents':self.classes[i]['parents']} for i in ids[:20]]}
    def audit(self):
        classes=self.classes; depths={};cycles=set()
        # Minimum depth from known asserted roots, with external roots counted as depth 1.
        children=defaultdict(list);queue=[]
        from collections import deque
        for iri,row in classes.items():
            for p in row['parents']:children[p].append(iri)
            if not row['parents']:depths[iri]=0;queue.append(iri)
            elif all(p not in classes for p in row['parents']):depths[iri]=1;queue.append(iri)
        q=deque(queue)
        while q:
            a=q.popleft()
            for b in children[a]:
                d=depths[a]+1
                if b not in depths or d<depths[b]:depths[b]=d;q.append(b)
        return {'source':self.data['source'],'sha256':self.data['sha256'],'classes':len(classes),'properties':dict(Counter(r['kind'] for r in self.data['properties'].values())), 'named_subclass_links':sum(len(r['parents']) for r in classes.values()),'no_named_parent':sum(not r['parents'] for r in classes.values()),'multiple_named_parents':sum(len(r['parents'])>1 for r in classes.values()),'deprecated_classes':sum(r['deprecated'] for r in classes.values()),'depth_histogram':dict(sorted(Counter(depths.values()).items())), 'without_reachable_named_root':len(classes)-len(depths),'anonymous_axioms_not_indexed':self.data['anonymous_axioms_not_indexed'],'policy':self.data['policy']}


def preferred_annotations(row, field, language='en', limit=None):
    """Keep legacy strings for extraction; select tagged annotations for review only."""
    entries=row.get('annotations',{}).get(field)
    if entries is None:
        # Legacy index cannot distinguish untagged from foreign text. Fail closed for definitions.
        return [] if field=='definitions' else list(row.get(field,[]))[:limit]
    preferred=[a['text'] for a in entries if a['lang'].split('-')[0]==language.lower()]
    fallback=[a['text'] for a in entries if a['lang'] in ('und','')]
    return list(dict.fromkeys(preferred+fallback))[:limit]
