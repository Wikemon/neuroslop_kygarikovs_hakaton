"""Признаки финального ансамбля. Все ключи матриц соответствуют listing_id."""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd


@dataclass
class DealFeatures:
    frames: dict[str, pd.DataFrame]
    chats: pd.DataFrame
    messages: pd.DataFrame
    strong_positive: pd.Series
    strong_negative: pd.Series
    context_columns: list[str]
    log_counts: pd.DataFrame


def ratio(a, b):
    return a / b.replace(0, np.nan)


def put(frame, name, values, zero=False):
    aligned = values.reindex(frame.index)
    frame[name] = aligned.fillna(0) if zero else aligned


def historical_stages(index):
    """Признаки исходной ветки по журналам внутри срока жизни объявления."""
    # Очищенные события/сообщения; интервалы ограничены сроком жизни объявления.
    data_dir = Path("data/data_wthout_anomailes")
    msg = pd.read_csv(data_dir / "messages_wthout_anomailes.csv")
    evt = pd.read_csv(data_dir / "events_wthout_anomailes.csv")
    dates = (
        pd.read_csv("data/listings.csv", usecols=["listing_id", "published_at", "closed_at"])
        .drop_duplicates("listing_id")
        .set_index("listing_id")
    )
    for col in dates:
        dates[col] = pd.to_datetime(dates[col], errors="coerce", format="mixed")

    def within_lifetime(df, t):
        df = df.join(dates, on="listing_id")
        df[t] = pd.to_datetime(df[t], errors="coerce", format="mixed")
        return df.loc[df[t].between(df.published_at, df.closed_at)].copy()

    msg = within_lifetime(msg, "sent_at").dropna(subset=["text"])
    evt = within_lifetime(evt, "event_time")
    msg = msg.sort_values(["listing_id", "chat_id", "sent_at"], kind="stable")
    s = (
        msg.text.str.lower()
        .str.replace("ё", "е")
        .str.replace(r"[^а-яa-z0-9]+", " ", regex=True)
        .str.strip()
    )
    buyer = msg.author.eq("buyer")
    seller = msg.author.eq("seller")
    patterns = {
        "intent": (buyer, r"^(?:беру|забираю|отложите для меня|хорошо договорились)\b"),
        "address": (
            buyer,
            r"^(?:куда подъехать|скиньте адрес|когда можно подъехать|во сколько удобно забрать)\b",
        ),
        "travel": (
            buyer,
            r"^(?:еду|выезжаю|уже подхожу|через \d+ минут буду|извините опаздываю)\b",
        ),
        "arrived": (buyer, r"^(?:подъехал|я на месте)\b"),
        "meet": (seller, r"^(?:спускаюсь|выхожу|сейчас выйду)\b"),
        "thanks": (buyer, r"^(?:спасибо(?: все отлично)?|все супер спасибо)$"),
        "refused": (
            buyer,
            r"купил в другом месте|не приеду|не смогу приехать|извините передумал|не возьму|посмотрел не подошло|не то что ожидал|^дорого спасибо$",
        ),
        "sold": (seller, r"^(?:продано|уже продано|извините уже продал|уже нет извините)$"),
        "waiting": (seller, r"^(?:вы приедете|вы где|ждать вас)\b"),
    }
    keys = ["listing_id", "chat_id"]
    g = msg.groupby(keys)
    chats = g.agg(
        last=("sent_at", "max"),
        first=("sent_at", "min"),
        close=("closed_at", "first"),
        n=("text", "size"),
    )
    for name, (author, pattern) in patterns.items():
        mask = author & s.str.contains(pattern, regex=True, na=False)
        chats[name] = msg.loc[mask].groupby(keys).sent_at.max()
    arr = chats.arrived.notna() & ~chats.refused.gt(chats.arrived)
    chats["actual_arrival"] = arr
    chats["confirmed_meet"] = arr & chats.meet.ge(chats.arrived)
    chats["after_arrival_thanks"] = arr & chats.thanks.gt(chats.arrived)
    chats["failed_arrival"] = chats.arrived.notna() & chats.refused.gt(chats.arrived)
    chats["travel_no_arrival"] = chats.travel.notna() & chats.arrived.isna()
    chats["intent_no_arrival"] = chats.intent.notna() & chats.arrived.isna()
    chats["late_refusal"] = chats.refused.notna() & (
        chats.intent.notna() | chats.travel.notna() | chats.arrived.notna()
    )
    chats["intent_or_address"] = chats.intent.notna() | chats.address.notna()
    chats["unanswered_wait"] = chats.waiting.notna() & chats.waiting.eq(chats["last"])
    stage = pd.DataFrame(index=index)
    for name in [
        "actual_arrival",
        "confirmed_meet",
        "after_arrival_thanks",
        "failed_arrival",
        "travel_no_arrival",
        "intent_no_arrival",
        "late_refusal",
        "intent_or_address",
        "unanswered_wait",
    ]:
        stage["stage_" + name + "_count"] = (
            chats[name].groupby(level=0).sum().reindex(index, fill_value=0)
        )
        stage["stage_" + name + "_share"] = (
            chats[name].groupby(level=0).mean().reindex(index, fill_value=0)
        )
    for name in ["arrived", "meet", "thanks", "refused", "sold", "travel"]:
        gap = (chats.close - chats[name]).dt.total_seconds() / 3600
        stage["stage_" + name + "_close_loghours"] = np.log1p(
            gap.groupby(level=0).min().reindex(index)
        )
        stage["stage_" + name + "_last24h"] = (
            gap.le(24).groupby(level=0).sum().reindex(index, fill_value=0)
        )
    # Отдельный канал телефонных контактов: время до закрытия, количество, динамика.
    phone = evt.loc[evt.event_type.eq("phone_view")].copy()
    phone["gap"] = (phone.closed_at - phone.event_time).dt.total_seconds() / 3600
    stage["phone_last_loghours"] = np.log1p(phone.groupby("listing_id").gap.min().reindex(index))
    for hours in [2, 12, 24, 48]:
        stage[f"phone_last_{hours}h"] = (
            phone.loc[phone.gap.le(hours)].groupby("listing_id").size().reindex(index, fill_value=0)
        )
    return stage, (len(evt), len(msg))


def load_logs(index):
    """Восстанавливаем интервалы и нормализуем текст с учётом суточного окна."""
    listings = (
        pd.read_csv("data/listings.csv")
        .drop_duplicates("listing_id")
        .set_index("listing_id")
        .reindex(index)
    )
    listings["pub"] = pd.to_datetime(listings.published_at, format="mixed", errors="coerce")
    listings["clo"] = pd.to_datetime(listings.closed_at, format="mixed", errors="coerce")
    bad = listings.clo < listings.pub
    listings.loc[bad, ["pub", "clo"]] = listings.loc[bad, ["clo", "pub"]].values
    messages = pd.read_csv("data/messages.csv").drop_duplicates()
    messages["t"] = pd.to_datetime(messages.sent_at, format="mixed", errors="coerce")
    messages = messages[
        messages.t.between(
            messages.listing_id.map(listings.pub),
            messages.listing_id.map(listings.clo) + pd.Timedelta(hours=24),
        )
        & messages.author.isin(["buyer", "seller"])
    ].copy()
    messages = messages.sort_values(["listing_id", "chat_id", "t"], kind="stable")
    events = pd.read_csv("data/events.csv").drop_duplicates()
    events["t"] = pd.to_datetime(events.event_time, format="mixed", errors="coerce")
    events = events[
        events.t.between(events.listing_id.map(listings.pub), events.listing_id.map(listings.clo))
    ].copy()
    messages["gap"] = (messages.listing_id.map(listings.clo) - messages.t).dt.total_seconds() / 3600
    events["gap"] = (events.listing_id.map(listings.clo) - events.t).dt.total_seconds() / 3600
    # Исправляем перестановку соседних букв, если словарь даёт ровно один вариант.
    words = "подъехал спускаюсь выхожу спасибо отлично договорились забираю отложите передумал приеду приехать опаздываю выезжаю подхожу продано продал подходит жду перенесем посмотрел подошло ожидал купил другом месте адрес удобно забрать".split()
    variants = {}
    for w in words:
        for i in range(len(w) - 1):
            v = w[:i] + w[i + 1] + w[i] + w[i + 2 :]
            if v != w:
                variants.setdefault(v, set()).add(w)
    fix_words = {v: next(iter(ws)) for v, ws in variants.items() if len(ws) == 1 and v not in words}
    raw = (
        messages.text.fillna("")
        .str.lower()
        .str.replace("ё", "е")
        .str.replace(r"[^а-яa-z0-9]+", " ", regex=True)
        .str.strip()
    )
    pat = re.compile(r"\b(?:" + "|".join(map(re.escape, fix_words)) + r")\b")
    messages["norm"] = raw.str.replace(pat, lambda m: fix_words[m.group()], regex=True)

    return listings, messages, events


def listing_activity(base_features, listings, messages, events):
    """Обновляем счётчики, историю продавца и длительности сообщений."""
    # Сохраняем счётчики карточки и отдельно считаем события в журнале.
    rebuilt = base_features.copy()
    index = rebuilt.index
    rebuilt["published_at"] = listings.pub.astype("string").astype(object)
    rebuilt["closed_at"] = listings.clo.astype("string").astype(object)
    rebuilt["lifetime_hours"] = (listings.clo - listings.pub).dt.total_seconds() / 3600
    rebuilt["lifetime_days"] = rebuilt.lifetime_hours / 24
    rebuilt["is_closed_first_day"] = rebuilt.lifetime_days.le(1).astype(int)
    rebuilt["is_closed_first_week"] = rebuilt.lifetime_days.le(7).astype(int)
    rebuilt["log_lifetime"] = np.log1p(rebuilt.lifetime_days)
    for c, n in [
        ("views", "views_total"),
        ("chats", "chats_total"),
        ("messages", "messages_total"),
        ("contacts", "contacts_total"),
    ]:
        rebuilt[c + "_per_day"] = rebuilt[n] / rebuilt.lifetime_days.clip(lower=1)
    for c, med in [
        ("views_per_day", "views_per_day_median"),
        ("lifetime_days", "median_lifetime_days"),
    ]:
        rebuilt[med] = rebuilt.groupby("base_title")[c].transform("median")
        rebuilt["relative_" + c] = ratio(rebuilt[c], rebuilt[med])
    month = listings.pub.dt.month
    for c in ["views_per_day", "contacts_per_day"]:
        grp = rebuilt.groupby([rebuilt.base_title, month])[c]
        med = rebuilt.groupby("base_title")[c].transform("median")
        rebuilt["seasonal_" + c] = ratio(
            grp.transform("median").where(grp.transform("count") >= 15, med).where(month.notna()),
            med,
        )
    contacts = rebuilt.contacts_total
    views = rebuilt.views_total
    product = rebuilt.base_title
    allcr = ratio(
        contacts.groupby(product).transform("sum"), views.groupby(product).transform("sum")
    )
    keys = [product, month]
    cr = ratio(contacts.groupby(keys).transform("sum"), views.groupby(keys).transform("sum"))
    rebuilt["seasonal_contact_conversion"] = ratio(
        cr.where(views.groupby(keys).transform("count") >= 15, allcr).where(month.notna()), allcr
    )
    contact = events[events.event_type.isin(["phone_view", "chat_start"])]
    g = events.groupby("listing_id")
    cg = contact.groupby("listing_id")
    for c, s in [
        ("unique_buyers", g.user_id.nunique()),
        ("buyer_actions", g.user_id.count()),
        ("unique_contact_buyers", cg.user_id.nunique()),
        ("contact_actions", cg.user_id.count()),
    ]:
        put(rebuilt, c, s, True)
    rebuilt["actions_per_buyer"] = ratio(rebuilt.buyer_actions, rebuilt.unique_buyers)
    rebuilt["contacts_per_buyer"] = ratio(rebuilt.contact_actions, rebuilt.unique_contact_buyers)
    first = cg.t.min()
    last = cg.t.max()
    put(rebuilt, "hours_before_first_contact", (first - listings.pub).dt.total_seconds() / 3600)
    put(rebuilt, "hours_after_last_contact", (listings.clo - last).dt.total_seconds() / 3600)
    put(rebuilt, "contact_activity_span", (last - first).dt.total_seconds() / 3600)
    put(
        rebuilt,
        "phone_view_is_last_event",
        events.sort_values("t").groupby("listing_id").event_type.last().eq("phone_view"),
        True,
    )
    phone_events = events[events.event_type.eq("phone_view")]
    starts = events[events.event_type.eq("chat_start")]
    rebuilt["has_both_contact_types"] = (
        index.isin(phone_events.listing_id) & index.isin(starts.listing_id)
    ).astype(int)
    users = (
        contact.dropna(subset=["user_id"])
        .groupby(["listing_id", "user_id"])
        .agg(n=("event_type", "size"), types=("event_type", "nunique"))
    )
    put(rebuilt, "buyers_with_chat_and_phone", users.types.eq(2).groupby(level=0).sum(), True)
    put(rebuilt, "repeat_contact_buyer_share", users.n.gt(1).groupby(level=0).mean(), True)
    put(
        rebuilt,
        "phone_viewers_last_24h",
        phone_events[phone_events.gap.le(24)].groupby("listing_id").user_id.nunique(),
        True,
    )
    # Считаем признаки чата с учётом суточного окна после закрытия.
    keys = ["listing_id", "chat_id"]
    g = messages.groupby(keys)
    chats = g.agg(
        n=("author", "size"),
        seller=("author", lambda a: a.eq("seller").sum()),
        first=("t", "min"),
        last=("t", "max"),
    )
    chats["duration"] = (chats["last"] - chats["first"]).dt.total_seconds() / 3600
    h = chats.groupby(level=0)
    for c, s, z in [
        ("max_messages_in_chat", h.n.max(), True),
        ("median_chat_length", h.n.median(), False),
        ("std_chat_length", h.n.std(), False),
        ("total_chat_messages", h.n.sum(), True),
        ("seller_messages_total", h.seller.sum(), True),
        ("unanswered_chats_share", chats.seller.eq(0).groupby(level=0).mean(), False),
        ("long_chats_share", chats.n.ge(8).groupby(level=0).mean(), False),
        ("max_chat_duration", h.duration.max(), False),
    ]:
        put(rebuilt, c, s, z)
    rebuilt["seller_message_share"] = ratio(
        rebuilt.seller_messages_total, rebuilt.total_chat_messages
    )
    reply = messages.author.eq("seller") & g.author.shift().eq("buyer")
    put(
        rebuilt,
        "median_seller_reply_hours",
        ((messages.t - g.t.shift()).dt.total_seconds() / 3600)[reply]
        .groupby(messages.listing_id)
        .median(),
    )
    put(rebuilt, "hours_after_last_message", messages.groupby("listing_id").gap.min().clip(lower=0))
    put(
        rebuilt,
        "messages_last_24h",
        messages[messages.gap.between(-24, 24)].groupby("listing_id").size(),
        True,
    )
    # В историю входят карточки, закрытые к моменту публикации текущей.
    H = listings.reset_index()[["listing_id", "seller_id", "pub", "clo", "close_type"]]
    pairs = H[["listing_id", "seller_id", "pub"]].merge(
        H[["listing_id", "seller_id", "clo", "close_type"]], on="seller_id", suffixes=("", "_prev")
    )
    pairs = pairs[(pairs.clo <= pairs.pub) & pairs.listing_id.ne(pairs.listing_id_prev)]
    put(rebuilt, "seller_previous_listings", pairs.groupby("listing_id").size(), True)
    for c, t in [
        ("blocks", "заблокировано"),
        ("expired", "истёк срок"),
        ("removed", "снято продавцом"),
    ]:
        put(
            rebuilt,
            "seller_previous_" + c,
            pairs.close_type.eq(t).groupby(pairs.listing_id).sum(),
            True,
        )
    rebuilt["seller_block_rate"] = ratio(
        rebuilt.seller_previous_blocks, rebuilt.seller_previous_listings
    )
    rebuilt["seller_expired_rate"] = ratio(
        rebuilt.seller_previous_expired, rebuilt.seller_previous_listings
    )
    rebuilt["seller_has_block_history"] = rebuilt.seller_previous_blocks.gt(0).astype(int)
    return rebuilt, chats, phone_events, starts


def conversation_stages(rebuilt, listings, messages, chats, phone_events):
    """Считаем стадии по каждому чату и агрегируем события по объявлению."""
    index = rebuilt.index
    keys = ["listing_id", "chat_id"]
    # Различаем просьбу перенести встречу и отказ от покупки.
    patterns = {
        "intent": (
            "buyer",
            r"^(?:беру|забираю|отложите для меня|хорошо договорились|договорились)\b",
        ),
        "address": (
            "buyer",
            r"^(?:куда подъехать|скиньте адрес|когда можно подъехать|во сколько удобно забрать)\b",
        ),
        "travel": (
            "buyer",
            r"^(?:еду|выезжаю|уже подхожу|через \d+ минут буду|извините опаздываю)\b",
        ),
        "arrived": ("buyer", r"^(?:подъехал|я на месте)\b"),
        "meet": ("seller", r"^(?:спускаюсь|выхожу|сейчас выйду)\b"),
        "thanks": ("buyer", r"^(?:спасибо(?: все отлично)?|все супер спасибо)$"),
        "refused": (
            "buyer",
            r"купил в другом месте|не приеду|не смогу приехать|извините передумал|не возьму|посмотрел не подошло|не то что ожидал|^дорого спасибо$",
        ),
        "sold": ("seller", r"^(?:продано|уже продано|извините уже продал|уже нет извините)$"),
        "waiting": ("seller", r"^(?:вы приедете|вы где|ждать вас)\b"),
        "ack": ("seller", r"^(?:хорошо жду|подходит жду)\b"),
        "reschedule": ("buyer", r"перенесем|перенести|другой день"),
    }
    for c, (role, regex) in patterns.items():
        chats[c] = (
            messages[
                messages.author.eq(role) & messages.norm.str.contains(regex, regex=True, na=False)
            ]
            .groupby(keys)
            .t.max()
        )
    chats["close"] = chats.index.get_level_values(0).map(listings.clo)
    arr = chats.arrived.notna() & ~chats.refused.gt(chats.arrived)
    flags = {
        "actual_arrival": arr,
        "confirmed_meet": arr & chats.meet.ge(chats.arrived),
        "after_arrival_thanks": arr & chats.thanks.gt(chats.arrived),
        "failed_arrival": chats.arrived.notna() & chats.refused.gt(chats.arrived),
        "travel_no_arrival": chats.travel.notna() & chats.arrived.isna(),
        "intent_no_arrival": chats.intent.notna() & chats.arrived.isna(),
        "late_refusal": chats.refused.notna()
        & (chats.intent.notna() | chats.travel.notna() | chats.arrived.notna()),
        "intent_or_address": chats.intent.notna() | chats.address.notna(),
        "unanswered_wait": chats.waiting.notna() & chats.waiting.eq(chats["last"]),
    }
    stages = pd.DataFrame(index=index)
    for c, s in flags.items():
        stages["stage_" + c + "_count"] = s.groupby(level=0).sum().reindex(index, fill_value=0)
        stages["stage_" + c + "_share"] = s.groupby(level=0).mean().reindex(index, fill_value=0)
    for c in ["arrived", "meet", "thanks", "refused", "sold", "travel"]:
        gap = (chats.close - chats[c]).dt.total_seconds() / 3600
        stages["stage_" + c + "_close_loghours"] = np.log1p(
            gap.groupby(level=0).min().reindex(index).clip(lower=0)
        )
        stages["stage_" + c + "_last24h"] = (
            gap.between(-24, 24).groupby(level=0).sum().reindex(index, fill_value=0)
        )
    stages["phone_last_loghours"] = np.log1p(
        phone_events.groupby("listing_id").gap.min().reindex(index)
    )
    for hours in [2, 12, 24, 48]:
        stages[f"phone_last_{hours}h"] = (
            phone_events[phone_events.gap.le(hours)]
            .groupby("listing_id")
            .size()
            .reindex(index, fill_value=0)
        )
    for c, k in [
        ("has_arrival_without_later_refusal", "actual_arrival"),
        ("has_mutual_meeting", "confirmed_meet"),
        ("has_handoff_thanks", "after_arrival_thanks"),
    ]:
        put(rebuilt, c, flags[k].groupby(level=0).any(), True)
    put(rebuilt, "buyer_refusal_share", chats.refused.notna().groupby(level=0).mean(), True)
    put(rebuilt, "has_seller_sold", chats.sold.notna().groupby(level=0).any(), True)
    # После первого приезда ищем сообщение о продаже в другом чате без действующего сигнала приезда.
    firstarr = chats.arrived.where(arr).groupby(level=0).min()
    other = chats.sold.gt(chats.index.get_level_values(0).map(firstarr)) & ~arr
    put(rebuilt, "has_unavailable_after_arrival_in_other_chat", other.groupby(level=0).any(), True)
    rebuilt["strong_chat_signal"] = (
        rebuilt.has_mutual_meeting.astype(bool)
        | rebuilt.has_handoff_thanks.astype(bool)
        | rebuilt.has_unavailable_after_arrival_in_other_chat.astype(bool)
    ).astype(int)
    for c, a, yes in [
        ("survey_changed_no_strong_chat", "Передумал продавать", False),
        ("survey_elsewhere_no_strong_chat", "Продал в другом месте", False),
        ("survey_avito_strong_chat", "Продал на Авито", True),
    ]:
        rebuilt[c] = (
            rebuilt["answer_type_" + a].eq(1) & rebuilt.strong_chat_signal.eq(int(yes))
        ).astype(int)
    return stages, patterns


def meeting_phone(rebuilt, listings, messages, events, chats, phone_events, starts, patterns):
    """Встречи с назначенным временем и телефонные контакты перед закрытием."""
    index = rebuilt.index
    keys = ["listing_id", "chat_id"]
    # Считаем отдельно признаки встречи и телефонных контактов.
    meeting = pd.DataFrame(index=index)
    phone_features = pd.DataFrame(index=index)

    def count(frame, c, s):
        frame[c] = s.reindex(index, fill_value=0).fillna(0)

    ack = chats.ack.notna() & ~chats.refused.gt(chats.ack) & ~chats.reschedule.gt(chats.ack)
    count(meeting, "ack_success", ack.groupby(level=0).sum())
    count(meeting, "ack_without_arrival", (ack & chats.arrived.isna()).groupby(level=0).sum())
    count(
        meeting,
        "postclose_thanks",
        messages[
            messages.gap.lt(0)
            & messages.author.eq("buyer")
            & messages.norm.str.contains(patterns["thanks"][1], regex=True)
        ]
        .groupby("listing_id")
        .size(),
    )
    T = (
        messages.text.fillna("")
        .str.lower()
        .str.extract(r"(сегодня|завтра|послезавтра).*?\b(\d{1,2}):(\d{2})\b")
    )
    valid = T[0].notna() & pd.to_numeric(T[1]).between(0, 23) & pd.to_numeric(T[2]).between(0, 59)
    T = T[valid]
    t = messages.loc[valid, ["listing_id", "chat_id", "t"]].copy()
    t["appointment"] = (
        t.t.dt.normalize()
        + pd.to_timedelta(T[0].map({"сегодня": 0, "завтра": 1, "послезавтра": 2}), unit="D")
        + pd.to_timedelta(pd.to_numeric(T[1]), unit="h")
        + pd.to_timedelta(pd.to_numeric(T[2]), unit="m")
    )
    t = t.groupby(keys).tail(1).join(chats[["ack", "refused", "reschedule"]], on=keys)
    t["gap"] = (t.listing_id.map(listings.clo) - t.appointment).dt.total_seconds() / 3600
    confirmed = t.ack.ge(t.t) & ~t.refused.gt(t.ack) & ~t.reschedule.gt(t.ack)
    count(meeting, "appointment_close", t[t.gap.between(-2, 48)].groupby("listing_id").size())
    count(
        meeting,
        "confirmed_appointment_close",
        t[confirmed & t.gap.between(-2, 48)].groupby("listing_id").size(),
    )
    meeting["appointment_abs_gap"] = t.gap.abs().groupby(t.listing_id).min().reindex(index)
    count(
        phone_features,
        "phone_24_72h",
        phone_events[phone_events.gap.between(24, 72)].groupby("listing_id").size(),
    )
    count(
        phone_features,
        "phone_72h_buyers",
        phone_events[phone_events.gap.le(72)].groupby("listing_id").user_id.nunique(),
    )
    price = events[events.event_type.eq("price_change")].groupby("listing_id").t.max()
    lp = phone_events.groupby("listing_id").t.max()
    phone_features["phone_after_price_hours"] = ((lp - price).dt.total_seconds() / 3600).reindex(
        index
    )
    phone_features["price_drop_phone_recent"] = (
        rebuilt.has_discount.eq(1) & phone_features.phone_72h_buyers.gt(0)
    ).astype(int)
    phone_features["phone_only_recent"] = (
        rebuilt.no_chats.eq(1) & phone_features.phone_72h_buyers.gt(0)
    ).astype(int)
    phone_features["phone_last_gap_fraction"] = ratio(
        (listings.clo - lp).dt.total_seconds() / 3600, rebuilt.lifetime_hours
    )
    phone_features["phone_counter_minus_logs"] = rebuilt.phone_views_total - phone_events.groupby(
        "listing_id"
    ).size().reindex(index, fill_value=0)
    phone_features["chat_counter_minus_logs"] = rebuilt.chats_total - starts.groupby(
        "listing_id"
    ).size().reindex(index, fill_value=0)

    return meeting, phone_features


def confirmations(index, listings, messages, chats):
    """Явные подтверждения покупателя и ограничения для семантической ветки."""
    keys = ["listing_id", "chat_id"]
    # Ищем явное подтверждение даже в чате без сообщения о приезде.
    N = messages.norm.str.replace(r"\s+", "", regex=True)
    thanks = messages.author.eq("buyer") & N.str.fullmatch(
        r"(?:всесуперспасибо|спасибовсеотлично|спасибосвеотлично|спасибовсеотилчно)"
    )
    thanks_chat = messages.loc[thanks].groupby(keys).t.max()
    chats["strong_thanks"] = thanks_chat
    success_thanks = chats.strong_thanks.notna() & ~chats.refused.gt(chats.strong_thanks)
    arrive = chats.arrived.notna() & ~chats.refused.gt(chats.arrived)
    confirm = pd.DataFrame(index=index)
    confirm["explicit_thanks_count"] = (
        success_thanks.groupby(level=0).sum().reindex(index, fill_value=0)
    )
    confirm["explicit_thanks_without_arrival"] = (
        (success_thanks & ~arrive).groupby(level=0).sum().reindex(index, fill_value=0)
    )
    confirm["arrival_count"] = arrive.groupby(level=0).sum().reindex(index, fill_value=0)
    confirm["explicit_thanks_gap"] = np.log1p(
        (chats.close - chats.strong_thanks)
        .dt.total_seconds()
        .div(3600)
        .groupby(level=0)
        .min()
        .reindex(index)
        .clip(lower=0)
    )
    # Здесь считаем чаты с ответом продавца о продаже без дополнительного условия на время.
    confirm["sold_share"] = chats.sold.notna().groupby(level=0).mean().reindex(index, fill_value=0)
    confirm["sold_count"] = chats.sold.notna().groupby(level=0).sum().reindex(index, fill_value=0)
    # Признак срабатывает по благодарности или по приезду при снятии карточки продавцом.
    strong_positive = (
        confirm.explicit_thanks_count.gt(0)
        | (confirm.arrival_count.gt(0) & listings.close_type.eq("снято продавцом"))
    ) & ~listings.close_type.eq("заблокировано")
    strong_negative = listings.chats_total.eq(0) & listings.phone_views_total.eq(
        0
    ) | listings.close_type.eq("заблокировано")

    return confirm, strong_positive, strong_negative


def other_listings(index, listings, rebuilt):
    """Контакты покупателя и продавца по остальным карточкам."""
    # Собираем наблюдаемые действия покупателя по разным объявлениям.
    U = pd.read_csv("data/events.csv").drop_duplicates()
    U = U[U.user_id.notna()].copy()
    U["t"] = pd.to_datetime(U.event_time, format="mixed")
    U = U[U.t.between(U.listing_id.map(listings.pub), U.listing_id.map(listings.clo))]
    U["cat"] = U.listing_id.map(rebuilt.category)
    U["seller"] = U.listing_id.map(listings.seller_id)
    U["is_contact"] = U.event_type.isin(["chat_start", "phone_view"])
    U["phone"] = U.event_type.eq("phone_view")
    U["chat"] = U.event_type.eq("chat_start")
    U["favorite"] = U.event_type.eq("favorite")
    ug = U.groupby("user_id")
    uc = U.groupby(["user_id", "cat"])
    ul = U.groupby(["user_id", "listing_id"])
    us = U.groupby(["user_id", "seller"])
    U["other_listings"] = ug.listing_id.transform("nunique") - 1
    U["other_category_listings"] = uc.listing_id.transform("nunique") - 1
    U["other_seller_listings"] = us.listing_id.transform("nunique") - 1
    U["other_contacts"] = ug.is_contact.transform("sum") - ul.is_contact.transform("sum")
    U["other_phones"] = ug.phone.transform("sum") - ul.phone.transform("sum")
    U["other_chats"] = ug.chat.transform("sum") - ul.chat.transform("sum")
    U["other_favorites"] = ug.favorite.transform("sum") - ul.favorite.transform("sum")
    U["other_cat_contacts"] = uc.is_contact.transform("sum") - ul.is_contact.transform("sum")
    # Перед усреднением оставляем одну строку на пару «покупатель, объявление».
    buyer_features = pd.DataFrame(index=index)
    for n, mask in [
        ("contact", U.is_contact),
        ("phone", U.phone),
        ("chat", U.chat),
        ("fav", U.favorite),
    ]:
        T = U.loc[mask].drop_duplicates(["listing_id", "user_id"])
        g = T.groupby("listing_id")
        for c in [
            "other_listings",
            "other_category_listings",
            "other_seller_listings",
            "other_contacts",
            "other_phones",
            "other_chats",
            "other_favorites",
            "other_cat_contacts",
        ]:
            buyer_features[n + "_" + c + "_mean"] = np.log1p(g[c].mean().reindex(index))
            buyer_features[n + "_" + c + "_min"] = np.log1p(g[c].min().reindex(index))
        buyer_features[n + "_exclusive_share"] = (
            T.other_listings.eq(0).groupby(T.listing_id).mean().reindex(index)
        )
        buyer_features[n + "_exclusive_count"] = (
            T.other_listings.eq(0).groupby(T.listing_id).sum().reindex(index, fill_value=0)
        )
    # Вычитаем текущую карточку из статистики её продавца.
    seller_features = pd.DataFrame(index=index)
    sid = listings.seller_id
    for c in [
        "has_mutual_meeting",
        "has_arrival_without_later_refusal",
        "has_handoff_thanks",
        "has_seller_sold",
        "survey_avito_strong_chat",
        "no_contacts",
        "log_lifetime",
        "contacts_per_view",
    ]:
        a = rebuilt[c].astype(float)
        seller_features["seller_other_" + c] = (a.groupby(sid).transform("sum") - a) / (
            a.groupby(sid).transform("count") - a.notna().astype(int)
        ).replace(0, np.nan)
    seller_features["seller_other_listings"] = np.log1p(sid.groupby(sid).transform("size") - 1)
    return buyer_features, seller_features


def build_features(base_features):
    """Собираем три матрицы и оставляем источники для разбора примеров в ноутбуке."""
    stage, historical_counts = historical_stages(base_features.index)
    listings, messages, events = load_logs(base_features.index)
    rebuilt, chats, phone_events, starts = listing_activity(
        base_features, listings, messages, events
    )
    stages, patterns = conversation_stages(rebuilt, listings, messages, chats, phone_events)
    meeting, phone_features = meeting_phone(
        rebuilt, listings, messages, events, chats, phone_events, starts, patterns
    )
    confirm, strong_positive, strong_negative = confirmations(
        base_features.index, listings, messages, chats
    )
    buyer_features, seller_features = other_listings(base_features.index, listings, rebuilt)
    rebuilt = rebuilt.join(stages).join(meeting).join(phone_features)
    frames = {
        "baseline": base_features.join(stage),
        "semantic_rebuilt": rebuilt.join(confirm),
        "rebuild_buyer_seller": rebuilt.join(buyer_features).join(seller_features),
    }
    log_counts = pd.DataFrame(
        [historical_counts, (len(events), len(messages))],
        columns=["События", "Сообщения"],
        index=["Исходное окно", "Пересборка"],
    )
    return DealFeatures(
        frames,
        chats,
        messages,
        strong_positive,
        strong_negative,
        list(buyer_features) + list(seller_features),
        log_counts,
    )
