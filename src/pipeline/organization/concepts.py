"""Open vocabulary and typed retrieval hints; never OWL equivalence assertions."""
from collections import defaultdict
from ..ontology_hierarchy import norm, preferred_annotations
from ..scientific_event_frames import stable_id
from ..scientific_formula import parse_formula
# Atomic-number ordered symbols; class IRIs are checked against the actual index.
SYMBOLS="H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split()
ATOMIC_NUMBERS={s:i+1 for i,s in enumerate(SYMBOLS)}
CHEM="https://w3id.org/matsci/ontology/chemistry/"

ROOTS={'Process':'http://purl.obolibrary.org/obo/BFO_0000015','Material':'http://purl.obolibrary.org/obo/BFO_0000040','Property':'http://purl.obolibrary.org/obo/BFO_0000019'}
GENERIC=set(ROOTS.values())|{'http://www.w3.org/2002/07/owl#Thing','http://purl.obolibrary.org/obo/BFO_0000003','http://purl.obolibrary.org/obo/BFO_0000004'}
ALIASES={'crystallize':['crystallization'],'crystallizes':['crystallization'],'quenching':['rapid cooling','cooling'],'encapsulation':['sealing','containment'],'crystal growth':['growth','crystallization'],'synthesis':['material synthesis']}
class ConceptRegistry:
    def __init__(self,index):
        self.index=index;self._ancestry={};self.concepts={};self.children=defaultdict(set);self.words=defaultdict(set)
        for iri,row in index.classes.items():
            if row.get('deprecated'):continue
            for p in row.get('parents',[]):self.children[p].add(iri)
            for s in preferred_annotations(row,'labels')+preferred_annotations(row,'aliases'):
                for w in norm(s).split():self.words[w].add(iri)
    def ancestry(self,iri):
        if iri not in self._ancestry:self._ancestry[iri]=set(self.index.ancestors(iri))|{iri}
        return self._ancestry[iri]
    def compatible(self,iri,category):
        a=self.ancestry(iri); root=ROOTS.get(category)
        if root in a:return 'compatible'
        if any(r in a for k,r in ROOTS.items() if k!=category):return 'incompatible'
        return 'unknown'
    def describe(self,iri,relation,score,category,path):
        row=self.index.classes[iri]
        purpose=('mapping_candidate' if relation in ('label_match','elemental_substance_candidate') else 'reference' if relation in ('element_reference','constituent_element_reference') else 'context_hint' if relation in ('broader_label_hint','search_hint') else 'discovery_only')
        return dict(iri=iri,labels=preferred_annotations(row,'labels'),definitions=preferred_annotations(row,'definitions',limit=1),relation=relation,score=score,compatibility=self.compatible(iri,category),path=path,status='candidate',purpose=purpose)
    def register(self,label,category,evidence=()):
        # Case-sensitive formula identity, normalized process/property vocabulary.
        key=label if category=='Material' else norm(label)
        cid=stable_id('CON7_',category,key)
        if cid in self.concepts:
            c=self.concepts[cid];c['evidence_ids']=sorted(set(c['evidence_ids'])|set(evidence));return cid
        term=norm(label); queries=[term]+ALIASES.get(term,[]); ids=set()
        for q in queries:
            ids.update(self.index.labels.get(q,[]))
            for w in q.split():ids.update(self.words[w])
        ranked=[]
        for iri in ids:
            row=self.index.classes.get(iri,{})
            if not row or row.get('deprecated') or self.compatible(iri,category)=='incompatible':continue
            labels=[norm(x) for x in preferred_annotations(row,'labels')+preferred_annotations(row,'aliases')]
            best=None
            for x in labels:
                a=set(x.split());b=set(term.split());over=a&b
                if x==term: rel,score='label_match',1.0
                elif x in queries[1:]:rel,score='search_hint',0.8
                elif a and a<b:rel,score='broader_label_hint',0.6
                elif over:rel,score='lexical_related',0.3*len(over)/len(a|b)
                else:continue
                if best is None or score>best[0]:best=(score,rel)
            if best:ranked.append(self.describe(iri,best[1],best[0],category,[iri]))
        composition=parse_formula(label) if category=='Material' else None
        if category=='Material' and label in ATOMIC_NUMBERS:
            composition={'original':label,'normalized':label,'elements':[label],'symbolic':False,'variables':[],'terms':[[{'kind':'element','symbol':label,'coefficient':'1'}]]}
        if composition:
            # Formula constituents are search links, not equivalence of a compound and an element.
            element_only=label in ATOMIC_NUMBERS
            for sym in composition['elements']:
                z=ATOMIC_NUMBERS[sym]; atom=f'{CHEM}element/Z{z:03d}'; substance=f'{CHEM}elemental-substance/Z{z:03d}'
                if element_only:
                    ranked=[] # an elemental symbol is case-sensitive, not a word-overlap query
                    if substance in self.index.classes:ranked.append(self.describe(substance,'elemental_substance_candidate',.98,category,[substance]))
                else:
                    ranked=[a for a in ranked if a['relation']!='lexical_related']
                if atom in self.index.classes:ranked.append(self.describe(atom,'element_reference' if element_only else 'constituent_element_reference',.9,category,[atom]))
        # De-duplicate by IRI without erasing the stronger typed association.
        best_by_iri={}
        for a in ranked:
            if a['iri'] not in best_by_iri or a['score']>best_by_iri[a['iri']]['score']:best_by_iri[a['iri']]=a
        ranked=list(best_by_iri.values())
        ranked.sort(key=lambda r:(-r['score'],r['compatibility']!='compatible',r['iri']))
        self.concepts[cid]=dict(id=cid,label=label,category=category,evidence_ids=sorted(set(evidence)),status='provisional',alignment_status='candidates_available' if ranked else 'unmapped',alignments=ranked[:12],composition=composition,owl_source_sha256=self.index.data['sha256'])
        return cid
    def related(self,cid,limit=25):
        c=self.concepts[cid]; cat=c['category']; found={}
        def add(iri,relation,score,path):
            if iri in GENERIC or iri not in self.index.classes or self.index.classes[iri].get('deprecated') or self.compatible(iri,cat)=='incompatible':return
            if iri not in found or score>found[iri]['score']:found[iri]=self.describe(iri,relation,score,cat,path)
        for a in c['alignments']:
            i=a['iri'];score=a['score'];add(i,a['relation'],score,[i])
            if score<0.6 or a['relation'] in ('element_reference','constituent_element_reference'):continue # no isotope expansion from composition
            row=self.index.classes[i]
            for eq in row.get('equivalent',[]):add(eq,'asserted_equivalent',score*.95,[i,eq])
            for child in sorted(self.children[i]):add(child,'asserted_subclass',score*.8,[i,child])
            for p in row.get('parents',[]):
                if p in GENERIC or p.endswith('/ElementalSubstance'):continue
                add(p,'asserted_parent',score*.7,[i,p])
                for sib in sorted(self.children[p]):
                    if sib!=i:add(sib,'shared_parent',score*.5,[i,p,sib])
        return sorted(found.values(),key=lambda x:(-x['score'],x['iri']))[:limit]

def merge_registries(models):
    """Aggregate provisional concepts by stable ID without conflating paper evidence IDs."""
    from copy import deepcopy
    result={};hashes={m['ontology_sha256'] for m in models}
    if len(hashes)>1:raise ValueError('Cannot merge registries from different OWL sources')
    for model in models:
        for c in model['concepts']:
            item=result.setdefault(c['id'],{**deepcopy(c),'evidence_ids':[],'occurrences':[]})
            if item['category']!=c['category'] or item['label']!=c['label'] and norm(item['label'])!=norm(c['label']):raise ValueError('Conflicting concept identity')
            item['occurrences'].append({'paper_id':model['paper_id'],'evidence_ids':c['evidence_ids'],'record_ids':[r['id'] for r in model['records'] if r.get('concept_id')==c['id']]})
    return list(result.values())
