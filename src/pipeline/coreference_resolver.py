"""Rank compatible antecedents; ties and weak generic references abstain."""
import re

def resolve(mention, candidates, *, focus_id=None):
    noun=mention.lower().strip().split()[-1].rstrip('s')
    ranked=[]
    for row in candidates:
        if row.get('role')!='specimen' or row.get('identity_status')=='unresolved_identity_candidate': continue
        kind=row.get('kind','').rstrip('s')
        if noun not in ('sample','specimen','it','they','them') and noun!=kind: continue
        score=4 if noun==kind else 2
        if row['id']==focus_id:score+=3
        ranked.append({'entity_id':row['id'],'score':score,'signals':{'type_match':noun==kind,'lineage_focus':row['id']==focus_id},'evidence':row['span']})
    ranked.sort(key=lambda r:(-r['score'],r['entity_id']))
    unique=ranked[0] if ranked and (len(ranked)==1 or ranked[0]['score']>ranked[1]['score']) else None
    return unique,ranked
