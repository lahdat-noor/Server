"""Bounded accepted-event evidence for the existing Azure Tilawah probe.

No inference, publication, movement application or Quran cursor mutation.
"""
from copy import deepcopy
from quran_text import normalize_arabic


def _cursor(session):
    t=session.word_progress;key=(t.surah,t.ayah)
    return (key,getattr(t,'occurrence_id',None),t.last_emitted_offset.get(key,-1),
            tuple(sorted(t.confirmed.get(key,()))))


def _scope(p,s):
    b=getattr(p,'bridge',None);gaps=getattr(s,'transport_gaps',())
    return (s.session_id,id(b),getattr(b,'identity',None),getattr(b,'origin',None),
            gaps[-1].get('generation',0) if gaps else 0,p.recitation_generation,
            p.machine.group_index,p.machine.rakah,getattr(p,'quran_origin',None))


def close(p,reason):
    e=getattr(p,'tilawah_episode',None)
    if e is not None:
        e['phase']='CLOSED';e['closedReason']=reason
        probe=getattr(p,'standing_probe',None)
        if probe and probe.get('tilawahEpisode'):p.standing_probe=None


def _valid(p,s,ready=False):
    e=getattr(p,'tilawah_episode',None)
    if not e or e['phase']=='CLOSED':return None
    if (e['scope']!=_scope(p,s) or e['cursor']!=_cursor(s)
            or getattr(p,'transport_gap_pending',False) or s.closed
            or (getattr(p,'external_azure',False) and not p.quran_healthy())):
        close(p,'SCOPE_OR_CURSOR_CHANGED');return None
    if ready and (e['phase'],len(e['takbirs'])) not in (('PENDING',1),('READY',2)):return None
    return e


def confirmed_marker(p,s,messages,markers):
    """Called only after ordinary canonical tracking accepted marker messages."""
    if p.machine.state!='STANDING_RECITATION' or p.context.tilawah_policy=='DISABLED':return
    key=p.machine.marker;db=s.environment['AYAH_WORDS'];t=s.word_progress
    if key not in markers or key not in db or (t.surah,t.ayah)!=key:return
    if not any((m.get('surah'),m.get('ayah'))==key and m.get('safety')=='SAFE_TO_DISPLAY'
               and not m.get('context_inferred_word_indices') and not m.get('historically_recovered_word_indices')
               for m in messages):return
    if (t.confirmed.get(key,set())!=set(range(len(db[key][0])))
            or t.contextual_gap_recovered.get(key,set()) or getattr(p,'transport_gap_pending',False)):return
    old=_valid(p,s)
    if old and old['marker']==key:return
    origin=getattr(p,'quran_origin',None)
    if origin is None:return
    p.tilawah_episode=dict(phase='ARMED',scope=_scope(p,s),cursor=_cursor(s),marker=key,
        markerSourceEnd=origin+p.evidence.total,
        markerBufferEpoch=s.continuous_audio_context.context_epoch,takbirs=[],closedReason=None)


def accepted_cue(p,s,before,evidence,reason):
    """Called after acceptance, before publication/last_evidence can be drained."""
    e=_valid(p,s)
    if not e:return
    after=p.machine.state
    first=(before=='STANDING_RECITATION' and after=='TILAWAH_PENDING' and reason=='TRANSITION')
    second=(before in ('TILAWAH_PENDING','TILAWAH_SUJUD') and after=='TILAWAH_PENDING'
            and reason=='AMBIGUOUS_POSTURE_CUE_OBSERVED')
    if evidence.get('cue')!='TAKBIR' or not (first or second):
        if after not in ('STANDING_RECITATION','TILAWAH_PENDING','TILAWAH_SUJUD'):close(p,'SUPERSEDED_MOVEMENT')
        return
    b=getattr(p,'bridge',None);start=evidence.get('sourceSampleStart');end=evidence.get('sourceSampleEnd')
    identity=getattr(b,'identity',None)
    if (not identity or evidence.get('source')!='AZURE_CONTINUOUS_ASR'
            or normalize_arabic(evidence.get('spokenText',''))!='الله اكبر'
            or evidence.get('session_id')!=identity[0]
            or str(evidence.get('broadcastSessionId'))!=identity[1]
            or evidence.get('azureRecognizerEpoch')!=identity[2]
            or not evidence.get('resultId') or type(start) is not int or type(end) is not int
            or not b.origin<=start<end<=b.fed or start<e['markerSourceEnd']):return
    receipt=dict(resultId=evidence['resultId'],callbackIndex=evidence['callbackIndex'],
        start=start,end=end,epoch=identity[2],before=before,after=after,
        bufferEpoch=s.continuous_audio_context.context_epoch)
    if first:
        if e['phase']!='ARMED':return
        e['takbirs']=[receipt];e['phase']='PENDING';return
    if e['phase']=='READY':
        close(p,'ADDITIONAL_TAKBIR_SUPERSEDES_PAIR');return
    if e['phase']!='PENDING' or len(e['takbirs'])!=1:return
    a=e['takbirs'][0]
    if (receipt['resultId']==a['resultId'] or receipt['callbackIndex']<=a['callbackIndex']
            or start<a['end']):return
    e['takbirs'].append(receipt);e['phase']='READY'


def _local(p,s):
    e=_valid(p,s,True)
    if e is None or p.machine.state!='TILAWAH_PENDING':return None
    db=s.environment['AYAH_WORDS'];key=e['marker'];nxt=(key[0],key[1]+1)
    if nxt not in db:return None
    return e,db,key,nxt


def activate_primary(p,s):
    """The accepted pair opens checking only, after cue boundaries are committed."""
    e=_valid(p,s,True)
    if not e or e['phase']!='READY' or e.get('primaryStarted') or p.machine.state!='TILAWAH_PENDING':return
    start=max(e['takbirs'][-1]['end'],p.evidence.last_cue_end)
    p.standing_probe=dict(start=start,end=start,expires=start+128000,hard_end=start+480000,
        epoch=e['takbirs'][-1]['epoch'],state=p.machine.state,generation=p.recitation_generation,
        kind='CONTINUATION',progress=[],progress_end=start,progress_sources=[])
    e['primaryStarted']=True
    bind_probe(p,s)
    p.recovery_log.append(dict(reason='TWO_TAKBIR_OPENS_CHECK_ONLY',state=p.machine.state,start=start))
    p.recovery_log=p.recovery_log[-128:]


def probe_kind(p,s,text,strict_kind):
    """Strict first, then one-ASR-token tolerance; never canonical-word skipping."""
    ctx=_local(p,s) if s is not None else None
    if ctx is None:return None
    e,db,key,nxt=ctx;words=normalize_arabic(text).split();target=db[nxt][0]
    # Strict local prefix/repetition; unrelated global uniqueness is insufficient.
    if _verified_words(words,db,key,nxt):
        # One detected cue is recovery, not the normal two-cue sequence. Keep
        # ambiguous short Azure prefixes closed; FC still verifies every word.
        if len(e['takbirs'])==2 or strict_kind=='CONTINUATION' or words==target:
            return 'CONTINUATION'
        return None
    if len(words)<3 or words[0]==target[0]:return None
    tail=words[1:]
    if len(tail)<2:return None
    # A single malformed token may account for at most two opening canonical
    # words. Require the complete remaining suffix, not arbitrary common words.
    matches=[j for j in (1,2) if j<len(target) and target[j:]==tail]
    if len(matches)!=1:return None
    local=[db[k][0] for k in (key,nxt,(key[0],key[1]+2)) if k in db]
    hits=sum(v[j:j+len(tail)]==tail for v in local for j in range(len(v)-len(tail)+1))
    return 'CONTINUATION' if hits==1 else None


def bind_probe(p,s):
    e=_valid(p,s,True)
    if e and p.standing_probe is not None:
        p.standing_probe['tilawahEpisode']=(e['scope'],tuple(a['resultId'] for a in e['takbirs']))


def probe_current(p,probe):
    b=getattr(p,'bridge',None);s=getattr(b,'session',None)
    if s is None:return False
    e=_valid(p,s,True)
    return bool(e and probe and probe.get('tilawahEpisode')==
        (e['scope'],tuple(a['resultId'] for a in e['takbirs']))
        and probe['start']>=e['takbirs'][-1]['end'])


def _verified_words(words,db,key,nxt):
    if len(words)<4:return False
    target=[]
    for a in range(nxt[1],nxt[1]+3):
        if (nxt[0],a) not in db:break
        target+=db[nxt[0],a][0]
    if words==target[:len(words)] and len(words)<=len(target):return True
    # Permit a nearby later ayah only when its heard prefix identifies exactly
    # one local canonical location. No skipped words become acoustic evidence.
    hits=[(k,j) for k in (key,nxt,(nxt[0],nxt[1]+1),(nxt[0],nxt[1]+2)) if k in db
          for j in range(len(db[k][0])-len(words)+1) if db[k][0][j:j+len(words)]==words]
    if len(hits)==1 and hits[0][1]==0 and nxt[1]<hits[0][0][1]<=nxt[1]+2:return True
    # Repeated marker words must be an actual canonical suffix; never manufacture
    # the next ayah or advance the cursor based on a missed Azure opening.
    prior=db[key][0]
    return len(words)<=len(prior) and words==prior[-len(words):]


def verify(p,s,raw,capture_start,capture_end):
    ctx=_local(p,s)
    if ctx is None or not probe_current(p,p.standing_probe):return None
    e,db,key,nxt=ctx
    if capture_start<e['takbirs'][-1]['end'] or capture_end<=capture_start:return None
    if not _verified_words(normalize_arabic(raw).split(),db,key,nxt):return None
    return dict(marker=list(key),expected=list(nxt),cursor=deepcopy(e['cursor']),
        takbirs=deepcopy(e['takbirs']),detectedTakbirCount=len(e['takbirs']),
        recoveryPath='TWO_TAKBIR_NORMAL' if len(e['takbirs'])==2 else 'ONE_DETECTED_TAKBIR_RECOVERY',
        inferredStanding=True,tilawahPerformedConfirmed=False)
