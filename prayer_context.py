"""Validated immutable Scheduling intake. Does not change Scheduling or Quran search."""
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import re

FARD = {'Fajr': 2, 'Dhuhr': 4, 'Asr': 4, 'Maghrib': 3, 'Isha': 4}


class ContextError(ValueError):
    pass


def integer(value, label, minimum=1, maximum=1000):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ContextError('Invalid ' + label)
    return value


@dataclass(frozen=True)
class Group:
    identity: str
    section: str
    count: int


@dataclass(frozen=True)
class ScheduledReading:
    group_id: str
    rakah_id: int
    rakah_number: int
    recitation_id: int
    order: int
    surah_id: int
    start_ayah: int
    end_ayah: int
    chain_id: object
    chain_order: object


@dataclass(frozen=True)
class Context:
    mode: str
    prayer_name: str
    groups: tuple
    digest: str
    dua_policy: str
    tilawah_policy: str
    fallback: bool
    broadcast_intent: str = 'LIVE'
    readings: tuple = ()
    structure_mode: str = 'PLANNED'
    gregorian_date: str = ''  # Validated provenance; never a calendar/policy override.

    @property
    def open_ended(self):
        return self.structure_mode == 'OPEN_ENDED'

    @property
    def event_driven(self):
        # Saved groups guide Quran lookup; they are not night-prayer ending proof.
        return self.prayer_name in ('Taraweeh', 'Qiyam', 'UNSPECIFIED_PRAYER')

    def scheduled_readings(self, group_id, rakah):
        return tuple(r for r in self.readings if r.group_id == group_id and r.rakah_number == rakah)

    def expected_recitation(self, rakah):
        """Conventional expectation, not proof of audible speech or posture.

        The wrapper supplies prayer/group/count, not per-rakah acoustic settings.
        Qiyam/Taraweeh (including Shaf/Witr) use the audible night-prayer default.
        """
        if type(rakah) is not int or rakah<1:return 'UNKNOWN'
        if self.prayer_name in ('Dhuhr','Asr'):return 'SILENT'
        if self.prayer_name in ('Maghrib','Isha'):return 'AUDIBLE' if rakah<=2 else 'SILENT'
        if self.prayer_name in ('Fajr','Qiyam','Taraweeh'):return 'AUDIBLE'
        return 'UNKNOWN'


def parse_context(raw, ayah_lengths):
    if not isinstance(raw, str) or len(raw.encode('utf-8')) > 65536:
        raise ContextError('Context exceeds 64 KiB')
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        raise ContextError('Invalid context JSON') from None
    if not isinstance(data, dict):
        raise ContextError('Context must be an object')
    mode = data.get('mode', 'PRAYER')
    if mode not in ('PRAYER', 'TEST'):
        raise ContextError('mode must be PRAYER or TEST')
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    intent = data.get('broadcastIntent', 'TEST' if mode == 'TEST' else 'LIVE')
    if intent not in ('LIVE', 'TEST') or (mode == 'TEST' and intent != 'TEST'):
        raise ContextError('broadcastIntent must be LIVE or TEST and agree with TEST mode')
    if intent == 'TEST':
        if data.get('testModeAcknowledged') is not True:
            raise ContextError('Explicit testModeAcknowledged required')
    p = data.get('context')
    if not isinstance(p, dict) or p.get('schemaVersion') != 1:
        if intent == 'TEST':
            raise ContextError('PRAYER_STRUCTURE_REQUIRED: rehearsal needs an explicit prayer and schemaVersion 1 context; no prayer or rakah count is assumed')
        raise ContextError('Wrapper schemaVersion 1 required')
    name = p.get('prayerName')
    if name == 'Other':
        name = 'UNSPECIFIED_PRAYER'  # Compatibility with earlier open-ended clients.
    if name not in (*FARD, 'Taraweeh', 'Qiyam', 'UNSPECIFIED_PRAYER'):
        raise ContextError('Unknown prayerName')
    structure_mode = data.get('structureMode', 'PLANNED')
    if structure_mode not in ('PLANNED','OPEN_ENDED'):
        raise ContextError('Unknown structureMode')
    if name == 'UNSPECIFIED_PRAYER' and structure_mode != 'OPEN_ENDED':
        raise ContextError('UNSPECIFIED_PRAYER requires OPEN_ENDED')
    if structure_mode == 'OPEN_ENDED' and (name not in ('Taraweeh','Qiyam','UNSPECIFIED_PRAYER')
            or data.get('structureIntent') != 'INTENTIONALLY_UNSPECIFIED'
            or data.get('planLoadStatus') != ('NOT_APPLICABLE' if name == 'UNSPECIFIED_PRAYER' else 'SUCCESS_ABSENT')):
        raise ContextError('OPEN_ENDED requires explicit unspecified context and matching plan provenance')
    for flag in ('hasPrayer', 'hasPlan'):
        if type(p.get(flag)) is not bool:
            raise ContextError('Boolean ' + flag + ' required')
    # Identity fields are provenance, not authorization. Auth uses admitted session.
    integer(p.get('scheduleId'), 'scheduleId', maximum=2**63-1)
    # Unity's CurrentDayId is decimal; JObject may serialize it as 1.0.
    day = p.get('dayId')
    if type(day) is float and day.is_integer():
        day = int(day)
    integer(day, 'dayId', maximum=31)
    integer(p.get('prayerId'), 'prayerId', maximum=8)
    expected_id = {'Fajr': 1, 'Dhuhr': 2, 'Asr': 3, 'Maghrib': 4, 'Isha': 5,
                   'Taraweeh': 6, 'Qiyam': 7, 'UNSPECIFIED_PRAYER': 8}[name]
    if p['prayerId'] != expected_id:
        raise ContextError('prayerId/name mismatch')
    from datetime import date
    try:
        owning_date = date.fromisoformat(p.get('gregorianDate', '')).isoformat()
    except (TypeError, ValueError):
        raise ContextError('Gregorian date required') from None
    rows = p.get('rakahs')
    if not isinstance(rows, list) or len(rows) > 100:
        raise ContextError('rakahs must be an array of at most 100 rows')
    readings = []
    fallback = not p['hasPrayer'] and structure_mode != 'OPEN_ENDED'
    if structure_mode == 'OPEN_ENDED':
        if (p['hasPrayer'] or p['hasPlan'] or rows
                or any(p.get(k) is not None for k in ('totalRakahCount','mainRakahCount','tasleemCount'))):
            raise ContextError('OPEN_ENDED cannot reinterpret saved/partial structure or supplied totals')
        groups = () # No dummy lengths, sections or future groups.
    elif fallback:
        if rows or p['hasPlan'] or name not in FARD:
            raise ContextError('Missing schedule structure allowed only for named Fard fallback')
        groups = (Group('main-1', 'main', FARD[name]),)
    else:
        if not rows:
            raise ContextError('Existing prayer must include rakah structure')
        ids, group_rows, reading_count = set(), {}, 0
        seen_groups, last_group = set(), None
        for r in rows:
            if not isinstance(r, dict):
                raise ContextError('Invalid rakah record')
            rid = integer(r.get('rakahId'), 'rakahId', maximum=2**31-1)
            if rid in ids:
                raise ContextError('Duplicate rakahId')
            ids.add(rid)
            section = r.get('section')
            if section not in ('main', 'shaf', 'witr'):
                raise ContextError('Unknown rakah section')
            number = r.get('tasleemNumber')
            if name in FARD:
                if section != 'main' or number not in (None, 1):
                    raise ContextError('Fard has exactly one main group')
                key = ('main', 1)
            else:
                if section == 'main':
                    integer(number, 'tasleemNumber', maximum=50)
                elif number is not None:
                    integer(number, 'tasleemNumber', maximum=50)
                key = (section, number if section == 'main' else section)
            if key != last_group:
                if key in seen_groups:
                    raise ContextError('Noncontiguous prayer group')
                seen_groups.add(key)
                last_group = key
            group_rows.setdefault(key, []).append(integer(r.get('rakahNumber'), 'rakahNumber', maximum=4))
            recitations = r.get('recitations', [])
            if not isinstance(recitations, list) or len(recitations) > 100:
                raise ContextError('Invalid recitations')
            rec_ids = set()
            for order, c in enumerate(recitations, 1):
                if not isinstance(c, dict):
                    raise ContextError('Invalid recitation')
                cid = integer(c.get('recitationId'), 'recitationId')
                if cid in rec_ids:
                    raise ContextError('Duplicate recitationId')
                rec_ids.add(cid)
                surah = integer(c.get('surahId'), 'surahId', maximum=114)
                start = integer(c.get('startAyah'), 'startAyah')
                end = integer(c.get('endAyah'), 'endAyah')
                if start > end or end > ayah_lengths.get(surah, 0):
                    raise ContextError('Recitation outside canonical surah range')
                if c.get('chainId') is not None and not isinstance(c['chainId'], str):
                    raise ContextError('Invalid chainId')
                if c.get('chainOrder') is not None:
                    integer(c['chainOrder'], 'chainOrder')
                readings.append(ScheduledReading(f'{key[0]}-{key[1]}', rid, r['rakahNumber'],
                    cid, order, surah, start, end, c.get('chainId'), c.get('chainOrder')))
                reading_count += 1
        if p['hasPlan'] != bool(reading_count):
            raise ContextError('hasPlan inconsistent with recitations')
        main_count = sum(1 for r in rows if r['section'] == 'main')
        if (type(p.get('totalRakahCount')) is not int or type(p.get('mainRakahCount')) is not int
                or p.get('totalRakahCount') != len(rows) or p.get('mainRakahCount') != main_count):
            raise ContextError('Rakah count mismatch')
        groups = []
        for (section, number), numbers in group_rows.items():
            count = len(numbers)
            if numbers != list(range(1, count + 1)):
                raise ContextError('Rakah numbering must start at 1 within each group')
            expected = FARD.get(name) if name in FARD else (2 if section != 'witr' else count)
            if count != expected or (section == 'witr' and count not in (1, 3)):
                raise ContextError('Unsupported group structure')
            groups.append(Group(f'{section}-{number}', section, count))
        if name in FARD and len(groups) != 1:
            raise ContextError('Fard requires one group')
        if name not in FARD:
            sections = [g.section for g in groups]
            if sections != sorted(sections, key={'main': 0, 'shaf': 1, 'witr': 2}.get):
                raise ContextError('Expected main groups, then Shaf, then Witr')
            main_numbers = [k[1] for k in group_rows if k[0] == 'main']
            if main_numbers != list(range(1, len(main_numbers) + 1)):
                raise ContextError('Main Tasleem numbers must be contiguous')
            tc = p.get('tasleemCount')
            if tc is not None and (type(tc) is not int or tc != len(main_numbers)):
                raise ContextError('tasleemCount must count main two-rakah groups')
        groups = tuple(groups)
    dua = data.get('duaPolicy', 'DISABLED')
    tilawah = data.get('tilawahPolicy', 'DISABLED')
    if dua not in ('DISABLED', 'WITR_POST_RUKU_EXPLICIT_PHRASE','CONTEXTUAL_POST_RUKU_EXPLICIT_PHRASE'):
        raise ContextError('Unknown duaPolicy')
    if dua == 'CONTEXTUAL_POST_RUKU_EXPLICIT_PHRASE' and name not in ('Taraweeh', 'Qiyam'):
        raise ContextError('Contextual DUA requires a night prayer')
    if dua == 'WITR_POST_RUKU_EXPLICIT_PHRASE' and (structure_mode != 'PLANNED' or name not in ('Qiyam', 'Taraweeh') or not any(g.section == 'witr' for g in groups)):
        raise ContextError('DUA requires scheduled Witr')
    if tilawah not in ('DISABLED', 'MARKER_THEN_TAKBIR_AND_SUJUD_DHIKR'):
        raise ContextError('Unknown tilawahPolicy')
    # Accept legacy client policies, but derive eligibility from confirmed identity.
    # Keep the input digest unchanged for immutable/idempotent initialization.
    if name in ('Taraweeh', 'Qiyam'):
        dua = 'CONTEXTUAL_POST_RUKU_EXPLICIT_PHRASE'
    return Context(mode, name, groups, digest, dua, tilawah, fallback, intent, tuple(readings), structure_mode, owning_date)


def context_receipt(raw):
    """Exact submitted UTF-8 bytes, distinct from the existing canonical digest."""
    digest = hashlib.sha256(raw.encode('utf-8')).hexdigest() if isinstance(raw, str) else None
    return dict(diagnostic_id=digest[:16] if digest else None, submitted_context_digest=digest)


def backend_revision():
    path = Path(__file__).with_name('BUILD_REVISION')
    try:
        value = path.read_text(encoding='utf-8').strip()
        return value if re.fullmatch(r'[A-Za-z0-9_.-]{1,128}', value) else None
    except OSError:
        return None


def accepted_context_summary(context):
    """Only installed normalized structure; no user/mosque/DB identities or speech."""
    groups = [dict(groupId=g.identity, section=g.section, rakahCount=g.count,
                   rakahNumbers=list(range(1, g.count + 1)),
                   mainTasleemNumber=int(g.identity.split('-')[1]) if g.section == 'main' else None)
              for g in context.groups]
    return dict(context_digest=context.digest, prayerName=context.prayer_name,
        mode=context.mode, broadcast_intent=context.broadcast_intent, schedule_fallback=context.fallback,
        gregorianDate=context.gregorian_date, structureMode=context.structure_mode,
        group_count=None if context.open_ended else len(groups), groups=groups,
        mainGroupCount=sum(g.section=='main' for g in context.groups),
        mainRakahCount=sum(g.count for g in context.groups if g.section=='main'),
        totalRakahCount=None if context.open_ended else sum(g.count for g in context.groups),
        # Saved main Tasleems are distinct from total group-ending Tasleems.
        tasleemCount=None if context.open_ended else sum(g.section=='main' for g in context.groups),
        groupEndingTasleemCount=None if context.open_ended else len(groups),
        readings=[dict(groupId=r.group_id,rakahNumber=r.rakah_number,order=r.order,
                       surahId=r.surah_id,startAyah=r.start_ayah,endAyah=r.end_ayah) for r in context.readings],
        hasWitr=any(g.section=='witr' for g in context.groups),
        hasShaf=any(g.section=='shaf' for g in context.groups),
        duaPolicy=context.dua_policy, tilawahPolicy=context.tilawah_policy,
        eventDrivenNightPrayer=context.prayer_name in ('Taraweeh', 'Qiyam'))


def log_context(prefix, record):
    logging.getLogger('uvicorn.error').info('%s %s', prefix,
        json.dumps(record,ensure_ascii=False,separators=(',', ':')))
