"""Unified bounded canonical recovery decisions; never recognition or location votes.

Shared by native contiguous emission and bounded forward resynchronization. Proof
coordinates are transcript tokens/window samples, never aligned word times.
"""
import os
from collections import defaultdict
from copy import deepcopy


class AdaptiveSingleWordRecovery:
    """Authorize bounded contiguous omission handling from existing canonical proof.
    
    Recovery is not an independent Locator vote. Callers must preserve source
    freshness, position continuity and the distinction between observed/inferred
    positions when recording and publishing the decision."""
    def __init__(self, env):
        self.env=env
        self.db=env['AYAH_WORDS']
        self.positions=defaultdict(list)
        for key,(words,_) in self.db.items():
            for j,w in enumerate(words):self.positions[w].append((*key,j))
        self.cache={}
        self.compensation_ceiling=4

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

    def authorize(self, tracker, left_key, floor, target, start, pending, forward_confirmed=False):
        """One bounded decision for a contiguous omission, never a location vote.

        Configurable provisional ceiling (initially four), no whole ayah, no inferred left anchor, no unknown
        tokens between anchors and no competing literal Quran interpretation.
        Both anchors must occur adjacently in ONE original ASR query. This is
        contextual display recovery, not proof the missing words were spoken.
        Detached later verses, silence and elapsed time cannot authorize it.
        """
        from hashlib import sha256
        db=self.db;source=tracker._source
        if not self.fresh_update(tracker) or left_key not in db or target not in db:
            return []
        if forward_confirmed:
            # Location was already resolved by the existing exact forward gate.
            # This decision only caps canonical DISPLAY compensation, not resync.
            if (target[0]!=left_key[0] or target<left_key or floor<0
                    or (target==left_key and start<=floor)
                    or start not in pending or not self.exact(source_for_target :=
                        tracker.ledger.positions.get((*target,start),{}).get('latest',{}),target,start)
                    or not self.same(source_for_target,source)):
                return []
            path=[]
            for a in range(left_key[1],target[1]+1):
                k=(left_key[0],a)
                if k not in db:return []
                first=floor+1 if k==left_key else 0
                last=start if k==target else len(db[k][0])
                path.extend((*k,j) for j in range(first,last))
            missing=[p for p in path if p[2] not in tracker.confirmed.get(p[:2],set())]
            if not 1<=len(missing)<=self.compensation_ceiling:return []
            rules=[]
            for k in sorted({p[:2] for p in missing}):
                indices=[p[2] for p in missing if p[:2]==k]
                rules.append(dict(surah=k[0],ayah=k[1],missing_word_index=indices[0],missing_word_indices=indices,
                    gap_kind='FORWARD_RESYNC_CANONICAL_GAP',action='CANONICAL_BACKFILL',
                    observed_in_asr=False,can_prove_spoken=False,label='CONTEXT_INFERRED',
                    left_source=deepcopy(tracker.ledger.positions[(*left_key,floor)]['latest']),
                    right_source=deepcopy(source_for_target),continuity='CONFIRMED_SAME_SURAH_FORWARD_POSITION',
                    maximum_gap_words=self.compensation_ceiling,competing_locations=[list((*target,start))]))
            tracker._log('UNIFIED_CONTEXT_RECOVERY',rules=rules,acoustic_votes_added=0)
            return rules
        if not (self.env['ENABLE_SINGLE_WORD_CONTEXT_BACKFILL'] and self.env['ENABLE_SINGLE_WORD_CONTEXT_GAP_DIAGNOSTICS']):
            return []
        if target[0]!=left_key[0] or target[1] not in (left_key[1],left_key[1]+1) or floor<0:
            return []
        path=[(*left_key,j) for j in range(floor+1,len(db[left_key][0]))]
        if target==left_key:path=[(*target,j) for j in range(floor+1,start)]
        else:path += [(*target,j) for j in range(start)]
        missing=[p for p in path if p[2] not in tracker.confirmed.get(p[:2],set())]
        if not 1<=len(missing)<=self.compensation_ceiling or missing!=path or any(
                sum(p[:2]==k for p in missing)==len(db[k][0]) for k in {p[:2] for p in missing}):
            return []
        proofs=tracker.ledger.positions
        left=[];sources=[]
        for j in range(floor,max(-1,floor-4),-1):
            item=proofs.get((*left_key,j));p=item['latest'] if item else None
            if not p or not self.exact(p,left_key,j) or j in tracker.contextual_gap_recovered.get(left_key,set()):break
            if tracker._two_word_observed_scope.get((*left_key,j)) != (source['session_id'],tracker.occurrence_id,source['audio_context_epoch']):break
            left.insert(0,db[left_key][0][j]);sources.insert(0,p)
        right=[]
        for j in range(start,min(len(db[target][0]),start+4)):
            if j not in pending:break
            item=proofs.get((*target,j));p=item['latest'] if item else None
            if not p or not self.exact(p,target,j) or not self.same(p,source):break
            right.append(db[target][0][j])
        if len(left)<2 or len(right)<2:
            return []
        raw=source['original_normalized_tokens']
        norm=self.env['normalize_arabic']
        if (raw!=norm(source['hypothesis']).split() or
                sha256(source['hypothesis'].encode()).hexdigest()!=source['hypothesis_sha256']):return []
        if any(p['session_id']!=source['session_id'] or p['audio_context_epoch']!=source['audio_context_epoch']
               or p['sequence_number']>source['sequence_number'] for p in sources):return []
        query=left+right
        places=[i for i in range(len(raw)-len(query)+1) if raw[i:i+len(query)]==query]
        if len(places)!=1:return []
        fresh=source.get('prayer_occurrence_authorization',{}).get('fresh_token_start',0)
        if places[0]<fresh:return []
        # A literal complete alternative is a switch/skip candidate, not a typo.
        for s,a,j in self.positions.get(query[0],[]):
            if db[s,a][0][j:j+len(query)]==query:return []
        count=len(missing);hits=[]
        cachekey=(tuple(left),tuple(right),count)
        if cachekey not in self.cache:
            for k,(words,_) in db.items():
                tail=db.get((k[0],k[1]+1),([],[]))[0]
                flat=words+tail
                for i in range(len(left),len(words)+1):
                    if flat[i-len(left):i]==left and flat[i+count:i+count+len(right)]==right:
                        hits.append(((k[0],k[1]+1),0) if i==len(words) else (k,i))
            if len(self.cache)>=128:self.cache.pop(next(iter(self.cache)))
            self.cache[cachekey]=hits
        if self.cache[cachekey]!=[(missing[0][:2],missing[0][2])]:return []
        rules=[]
        for k in sorted({p[:2] for p in missing}):
            indices=[p[2] for p in missing if p[:2]==k]
            rules.append(dict(surah=k[0],ayah=k[1],missing_word_index=indices[0],missing_word_indices=indices,
                gap_kind='UNIFIED_BOUNDED_CONTEXT',action='CANONICAL_BACKFILL',
                observed_in_asr=False,can_prove_spoken=False,label='CONTEXT_INFERRED',
                left_source=deepcopy(sources[-1]),right_source=deepcopy(source),
                continuity='ONE_ORIGINAL_QUERY_EXACT_ADJACENT_ANCHORS',maximum_gap_words=self.compensation_ceiling,
                competing_locations=[list(missing[0])]))
        tracker._log('UNIFIED_CONTEXT_RECOVERY',rules=rules,acoustic_votes_added=0)
        return rules

