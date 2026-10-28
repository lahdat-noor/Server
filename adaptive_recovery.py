"""One-word canonical recovery decisions; never recognition or location votes.

Shared by E's native contiguous emitter and historical reconciliation. Proof
coordinates are transcript tokens/window samples, never aligned word times.
"""
from collections import defaultdict
from copy import deepcopy


class AdaptiveSingleWordRecovery:
    def __init__(self, env):
        self.env=env
        self.db=env['AYAH_WORDS']
        self.positions=defaultdict(list)
        for key,(words,_) in self.db.items():
            for j,w in enumerate(words):self.positions[w].append((*key,j))
        self.cache={}

    @staticmethod
    def point(source,key,j):
        return next((p for p in source.get('matched_canonical_positions',[])
            if (p['surah'],p['ayah'],p['canonical_word_index'])==(*key,j)),None)

    def exact(self,source,key,j):
        p=self.point(source,key,j)
        return bool(p and p['transcript_token']==self.db[key][0][j]
            and p.get('support_kind','EXACT_NORMALIZED_ASR_TOKEN')=='EXACT_NORMALIZED_ASR_TOKEN')

    @staticmethod
    def same(a,b):
        return all(a.get(k)==b.get(k) for k in ['session_id','audio_context_epoch','sequence_number',
            'inference_window_start_sample','inference_window_end_sample','hypothesis_sha256'])

    @staticmethod
    def fresh_update(tracker):
        current=tracker._source;previous=getattr(tracker,'_recovery_previous_source',None)
        if current['inference_window_end_sample']<=0:return False
        if previous and previous['session_id']==current['session_id']:
            if current['sequence_number']<=previous['sequence_number']:return False
            if current['audio_context_epoch']<previous['audio_context_epoch']:return False
            if (previous['audio_context_epoch']==current['audio_context_epoch'] and
                current['inference_window_end_sample']<=previous['inference_window_end_sample']):return False
        return True

    def footprints(self,left,right,boundary):
        cachekey=(tuple(left),tuple(right),boundary)
        if cachekey in self.cache:return self.cache[cachekey]
        hits=[]
        for key,(words,_) in self.db.items():
            if boundary:
                prior=(key[0],key[1]-1)
                if prior in self.db and self.db[prior][0][-len(left):]==left and words[1:1+len(right)]==right:
                    hits.append((*key,0))
            else:
                for gap in range(len(left),len(words)-len(right)):
                    if words[gap-len(left):gap]==left and words[gap+1:gap+1+len(right)]==right:
                        hits.append((*key,gap))
        if len(self.cache)>=128:self.cache.pop(next(iter(self.cache)))
        self.cache[cachekey]=hits
        return hits

    def rule(self,tracker,key,pending,floor,transcript,proofs=None,historical=False,forward=None):
        if getattr(tracker, '_observed_only_resync', False):
            return None
        env=self.env;db=self.db;current=tracker._source
        if not (env['ENABLE_SINGLE_WORD_CONTEXT_BACKFILL'] and env['ENABLE_SINGLE_WORD_CONTEXT_GAP_DIAGNOSTICS']):return None
        if tracker.surah is None or key not in db or key[0]!=tracker.surah:return None
        if not self.fresh_update(tracker):return None
        gap=floor+1;words=db[key][0]
        if any((r['surah'],r['ayah'])==key and r['missing_word_index']!=gap
            for r in tracker.last_context_gap_candidates):return None
        if gap<0 or gap+1>=len(words) or gap in pending:return None
        future={j for j in pending if j>gap}
        if not future or future!=set(range(gap+1,max(future)+1)):return None
        if floor>=0:
            leftkey=key;leftj=floor
        else:
            leftkey=(key[0],key[1]-1)
            if leftkey not in db:return None
            leftj=len(db[leftkey][0])-1
            if not historical and tracker.last_emitted_offset.get(leftkey,-1)!=leftj:return None
        if leftj in tracker.contextual_gap_recovered.get(leftkey,set()):return None
        if proofs is None:
            proofs={pos:item['latest'] for pos,item in tracker.ledger.positions.items()}
            if leftj not in tracker.confirmed.get(leftkey,set()):return None
        left=proofs.get((*leftkey,leftj));right=proofs.get((*key,gap+1))
        if not left or not right or not self.exact(left,leftkey,leftj) or not self.exact(right,key,gap+1):return None
        for src in [left,right]:
            if (src['session_id']!=current['session_id'] or src['audio_context_epoch']!=current['audio_context_epoch']
                or src['sequence_number']>current['sequence_number'] or src['inference_window_end_sample']>current['inference_window_end_sample']):return None
        if not historical and forward is None and not self.same(right,current):return None
        if left['sequence_number']>right['sequence_number'] or left['inference_window_end_sample']>right['inference_window_end_sample']:return None
        rp=self.point(right,key,gap+1);raw=right.get('matching_tokens',right['original_normalized_tokens'])
        ri=rp['matching_token_index']
        if ri is None or ri>=len(raw) or raw[ri]!=words[gap+1]:return None
        # Only a single original query supplies a right run. Overlap is not a vote.
        rights=[];right_sources=[]
        for j in range(gap+1,max(future)+1):
            src=proofs.get((*key,j))
            if not src or not self.exact(src,key,j) or not self.same(src,right):break
            p=self.point(src,key,j)
            if p['matching_token_index']!=ri+len(rights):break
            rights.append(words[j]);right_sources.append(src)
        if not rights:return None
        # Do not hide a second substitution/omission or reorder inside this ayah.
        remaining=words[gap+1:]
        available=raw[ri:ri+len(remaining)]
        if available!=remaining[:len(available)]:return None
        left_tokens=[]
        for j in range(leftj,max(-1,leftj-3),-1):
            src=proofs.get((*leftkey,j))
            if not src or not self.exact(src,leftkey,j):break
            left_tokens.insert(0,db[leftkey][0][j])
        strong_count=sum(self.exact(src,leftkey,pos[2]) for pos,src in proofs.items() if pos[:2]==leftkey)
        same_view=False;substitution=None;used_left=[]
        # Existing left commitment plus the actual right query must agree in order.
        for delta in [1,2]:
            li=ri-delta
            if li<0 or raw[li]!=db[leftkey][0][leftj]:continue
            n=1
            while n<len(left_tokens) and li-n>=0 and raw[li-n:li+1]==left_tokens[-n-1:]:n+=1
            used_left=left_tokens[-n:]
            canonical_prefix=db[leftkey][0][:leftj+1]
            prior=(leftkey[0],leftkey[1]-1)
            if prior in db:canonical_prefix=db[prior][0]+canonical_prefix
            if raw[:li+1]!=canonical_prefix[-(li+1):]:
                # Historical reconciliation can contain two SEPARATE one-word
                # gaps in adjacent ayahs. A previously authorized gap is not
                # an acoustic word; a real observed word must bridge them.
                recovered=getattr(tracker,'_historical_context_gaps',{}).get(leftkey,set())
                if not (historical and floor<0 and len(recovered)==1 and max(recovered)<leftj):continue
                observed_prefix=[w for j,w in enumerate(db[leftkey][0][:leftj+1]) if j not in recovered]
                if raw[:li+1]!=observed_prefix[-(li+1):]:continue
            if delta==2:
                substitution=raw[li+1]
                # Repetition/reordering of a known target word is not an ASR typo.
                if substitution in words:return None
            same_view=True;break
        if not same_view:
            if ri!=0 or left['sequence_number']>=right['sequence_number'] or left['inference_window_end_sample']>=right['inference_window_end_sample']:return None
            if db[leftkey][0][leftj] in raw:return None
            used_left=left_tokens
        if not used_left:return None
        unique_right=len(self.positions[rights[0]])==1
        if len(rights)==1 and forward is None and not (same_view and len(used_left)>=2 or unique_right and strong_count>=2):return None
        hits=self.footprints(used_left,rights,floor<0)
        if forward is not None:
            tokens=env['normalize_arabic'](forward['hypothesis']).split()
            hits=[p for p in hits if (p[0],p[1]+1) in db and tokens and tokens==db[(p[0],p[1]+1)][0][:len(tokens)]]
        if hits!=[(*key,gap)]:return None
        if same_view:
            query=used_left+([substitution] if substitution is not None else [])+rights
            # An equally literal Quran phrase is a competing interpretation.
            if any(db[(s,a)][0][j:j+len(query)]==query for s,a,j in self.positions[query[0]]):return None
        if forward is not None:
            following=(key[0],key[1]+1)
            tokens=env['normalize_arabic'](forward['hypothesis']).split()
            if (following not in db or not tokens or tokens!=db[following][0][:len(tokens)]
                or forward['sequence_number']<=right['sequence_number']
                or forward['inference_window_end_sample']<=right['inference_window_end_sample']):return None
            if not tracker._is_fresh_acoustic_evidence(following):return None
            # Forward progress adds a distinct location constraint, never a vote
            # or an invented concatenated ASR hypothesis.
            if len(tokens)==1 and len(self.positions[tokens[0]])!=1:return None
        return dict(surah=key[0],ayah=key[1],missing_word_index=gap,missing_word=db[key][1][gap],
            gap_kind='WITHIN_AYAH' if floor>=0 else 'NEXT_AYAH_FIRST_WORD',
            evidence_mode='ADAPTIVE_SAME_HYPOTHESIS' if same_view else 'ADAPTIVE_ORDERED_PRIOR_CONTEXT',
            action='CANONICAL_BACKFILL',observed_in_asr=False,can_prove_spoken=False,label='CONTEXT_INFERRED',
            right_word_count=len(rights),right_anchor_unique=unique_right,second_right_anchor=len(rights)>1,
            left_source=deepcopy(left),right_sources=deepcopy(right_sources),
            competing_locations=[list(p) for p in hits],location_authority='UNCHANGED_E_LOCK',
            forward_source=deepcopy(forward),historical_reconciliation=historical)

    def historical_rule(self,tracker,key,observed,options):
        missing=set(range(max(observed)+1))-observed
        if len(missing)!=1:return None
        gap=next(iter(missing))
        # A later partial revision must not erase an earlier coherent query.
        # Try original supporting sources, not merged transcript strings.
        for right in reversed(options.get((*key,gap+1),[])):
            chosen={}
            for pos,sources in options.items():
                compatible=[s for s in sources if s['session_id']==right['session_id']
                    and s['audio_context_epoch']==right['audio_context_epoch']
                    and s['sequence_number']<=right['sequence_number']
                    and s['inference_window_end_sample']<=right['inference_window_end_sample']]
                same=[s for s in compatible if self.same(s,right)]
                if same or compatible:chosen[pos]=(same or compatible)[-1]
            chosen[(*key,gap+1)]=right
            rule=self.rule(tracker,key,observed,gap-1,tracker._source['hypothesis'],proofs=chosen,historical=True)
            if rule:return rule
        return None
