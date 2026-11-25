"""Additive presentation metadata only; never changes recognition decisions."""

PAYLOAD_FIELDS = (
    'contractVersion', 'displayType', 'standaloneType', 'surah', 'ayah',
    'ayahComplete', 'wordStart', 'wordEnd', 'canonicalWordCount',
    'sessionId', 'broadcastSessionId', 'sequenceNumber', 'fragmentIndex', 'messageId',
    'recitationOccurrenceId',
    'displaySequence', 'previousAyahIncomplete', 'unobservedQuranGaps',
    'action', 'currentState', 'eventType', 'previousState', 'prayerName',
    'groupId', 'groupIndex', 'rakah', 'evidence',
    'duaTranscriptId', 'duaSegmentIndex', 'duaTranscriptPhase',
    'duaSnapshotVersion', 'duaConfirmedText', 'duaProvisionalText', 'duaSourceEpoch', 'duaAdmissionRevoked', 'duaProvisionalInvalidated',
    'speechPhase', 'speechTranscriptId', 'speechSegmentIndex', 'speechTranscriptPhase',
    'structureMode', 'groupType', 'observedRakahTotal', 'rakahConfidence',
    'syncStatus', 'dimensions', 'reason',
    'visible', 'presentationLayer', 'durationMs', 'clearPolicy', 'clearTargetMessageId',
    'context_inferred_word_indices', 'word_evidence_labels', 'context_recovery_records', 'caption_basis',
    'quranPreviewVersion','quranPreviewId','quranPreviewRevision','quranPreviewPhase',
    'quranLocationStatus','captionEvidence','quranPreviewStartWord','quranPreviewEndWord',
    'quranPreviewOccurrenceId',
)


def annotate_messages(messages, session, sequence, ayah_words, broadcast_id=None):
    """Called under session/model locks after recognition, before retry caching.

    Only the session-owned presentation counter changes. Offsets are zero-based,
    end-exclusive; unsafe/empty diagnostics never consume a display ordinal.
    """
    progress = session.word_progress
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        message.update(contractVersion=1, sessionId=session.session_id,
                       broadcastSessionId=broadcast_id, sequenceNumber=sequence,
                       fragmentIndex=index,
                       messageId=f'{session.session_id}:{sequence}:{index}')
        if 'recitation_occurrence_id' in message:
            message['recitationOccurrenceId'] = message['recitation_occurrence_id']
        if message.get('quranPreviewVersion')==1 and message.get('quranPreviewPhase') in ('UPDATE','CANCEL'):
            message.update(contractVersion=2,displayType='QURAN_PREVIEW',action='SHOW_QURAN')
            session.display_sequence+=1
            message['displaySequence']=session.display_sequence
            continue
        if message.get('decision') == 'BASMALA_DISPLAY':
            message.update(displayType='STANDALONE', standaloneType='BASMALA')
            _order_display(message, session)
            continue
        key = (message.get('surah'), message.get('ayah'))
        canonical = ayah_words.get(key)
        if canonical is None:
            # Unknown/non-Quran messages are not guessed from their text.
            continue
        count = len(canonical[0])
        # Default only from the session's actual Quran occurrence. Explicit
        # old-occurrence fragments in a transition keep their existing identity.
        if 'recitationOccurrenceId' not in message:
            message['recitationOccurrenceId']=message.get('recitation_occurrence_id',progress.occurrence_id)
        start, end = message.get('matched_start_word'), message.get('matched_end_word')
        valid = (type(start) is int and type(end) is int and 0 <= start < end <= count)
        last = count - 1
        observed = last in progress.confirmed.get(key, ())
        inferred = (last in progress.contextual_gap_recovered.get(key, ()) or
                    last in progress.contextual_waw_recovered.get(key, ()))
        message.update(displayType='QURAN', wordStart=start, wordEnd=end,
                       canonicalWordCount=count,
                       ayahComplete=bool(valid and end == count
                                         and set(range(count)) <= progress.confirmed.get(key, set())
                                         and message.get('safety') == 'SAFE_TO_DISPLAY'))
        if message.get('decision')=='FATIHA_BASMALA_CONFIRMED' and key==(1,1):
            proof={p['canonical_word_index'] for src in message.get('evidence_records',[])
                for p in src['matched_canonical_positions'] if (p['surah'],p['ayah'])==key
                and p.get('support_kind')=='EXACT_NORMALIZED_ASR_TOKEN'
                and p.get('original_normalized_token_index') is not None}
            message['ayahComplete']=bool(valid and start==0 and end==count and
                proof==set(range(count)) and message.get('safety')=='SAFE_TO_DISPLAY')
        _order_display(message, session)


def _order_display(message, session):
    if message.get('safety') == 'SAFE_TO_DISPLAY' and isinstance(message.get('text'), str) and message['text'].strip():
        session.display_sequence += 1
        message['displaySequence'] = session.display_sequence


def publication_metadata(message):
    return {key: message[key] for key in PAYLOAD_FIELDS if key in message}
