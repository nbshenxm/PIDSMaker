"""Realizable test-time adversarial transforms of the provenance event stream (CALIBER).

Applied during graph construction to TEST dates only, so a frozen detector (--from_weights)
scores the transformed stream. Every transform corresponds to an action an attacker on the
host can perform; nothing deletes or edits recorded events of other principals.

  --adversary='{"rename": true}'
      Attacker-created artifacts (attack processes/files whose label never occurs among benign
      nodes) are given the most frequent benign label of their type: the attacker names its
      dropped binary / files after common benign ones.
  --adversary='{"borrow": true}'
      Events issued by attack processes are re-attributed to the busiest benign process of the
      day: the attacker injects code into a long-lived benign process and acts from it.
  --adversary='{"substitute": true}'
      Attack syscalls are replaced by semantically equivalent ones within the model's edge
      vocabulary (SENDTO<->SENDMSG, RECVFROM<->RECVMSG).
  --adversary='{"dilute": n}'
      For every attack event, the attack process also reads n frequent benign files just before
      it: benign noise interleaved with the attack.
  --adversary='{"prime": h}'
      Each attack process reads frequent benign files at a steady rate during the h hours before
      its attack starts: it builds a benign-looking history first (temporal-memory priming).
  --adversary='{"guide": "/path/guide.json", ...}'
      Detector-guided mimicry (optimized against the frozen model; caliber_smoke/guide_build.py):
      the guide names the benign program the detector predicts best on the validation days, the
      file label it touches with the lowest loss, and its best-predicted (relation, target)
      actions. With a guide, rename uses these labels, borrow injects into the busiest process
      of that program, and dilute/prime pad with its actions instead of reads of frequent files.
  --adversary='{"host": "/path/hosts.json", "host_mode": "freq" | "loss", ...}'
      Per-action hosting (caliber_smoke/hosts_build.py). Every attack event is issued from the
      benign program that, on the benign validation days, performs that action (direction,
      relation, type of the other endpoint) most often ("freq": living off the land, the action
      looks common in the environment) or whose such events the frozen detector predicts best
      ("loss": detector-guided mimicry, per action). The attacker injects into / drives that
      program; the busiest benign instance of the program on the test day is used, and every
      instance used joins the attack's ground truth (as the borrower does).
  --adversary='{"camo": true}'
      Target camouflage for network endpoints: attacker endpoints (labels never seen among benign
      netflows) take the most frequent benign endpoint label (command and control through a
      commonly contacted service). With "rename", all of the attack's own targets look benign.
  --adversary='{"camo": true, "camo_table": "/path/camo.json", "camo_mode": "freq" | "loss"}'
      Detector-guided label mimicry (caliber_smoke/camo_build.py): renamed processes and files and
      camouflaged endpoints copy the label of the benign node of their type that the table names:
      the most common one ("freq") or the one whose edges the frozen detector predicts best on the
      benign validation days ("loss").
  --adversary='{"rehearse": h}'
      Novelty laundering by rehearsal: every event of an attack process is also issued h hours earlier
      (a copy with its own event id), so that the attack's own interactions already appear in the
      entity's history beyond CALIBER's 24 h lookback. Built once from the database, because
      construction reads one day at a time; copies land only on test days (a copy that would fall on an
      unrecorded or validation day is dropped; adversary.json records how many landed).
      Combined with "host", the copies are issued by the same per-action hosts as the attack (staging
      inside long-lived benign programs); the rehearsal windows do not join the hosts' ground truth.
Keys can be combined. The spec enters the construction hash only when set (pipeline.py).
"""

import json
from collections import Counter

EQUIV = {"EVENT_SENDTO": "EVENT_SENDMSG", "EVENT_SENDMSG": "EVENT_SENDTO",
         "EVENT_RECVFROM": "EVENT_RECVMSG", "EVENT_RECVMSG": "EVENT_RECVFROM"}
NS_H = 3600 * 10**9
_CTX = None          # transform context of the current construction run (cfg holds only primitives)


def _path_of(label):
    """Executable/file path of a construction label ('subject <path> <cmdline>', 'file <path>');
    guides name programs by path, the label table prefixes the type and appends the command line."""
    p = str(label).split(" ", 2)
    return p[1] if len(p) > 1 and p[0] in ("subject", "file", "netflow") else str(label)


def spec_of(cfg):
    s = getattr(cfg, "_adversary", "") or ""
    return json.loads(s) if s else None


def prepare(cfg, indexid2msg):
    """Apply renaming to the label table and build the context for event transforms.
    Returns (label table, True) when an adversary is set, else (label table, None); the
    context itself is kept in this module because yacs configs hold only primitive types."""
    global _CTX
    _CTX = None
    spec = spec_of(cfg)
    if not spec:
        return indexid2msg, None
    from pidsmaker.utils.labelling import get_ground_truth, ground_truth_attacks
    from pidsmaker.utils.utils import log

    gt, _, _ = get_ground_truth(cfg)
    gt = {str(n) for n in gt}             # index ids are strings in indexid2msg and event rows
    benign_labels = Counter()
    for nid, (ntype, label) in indexid2msg.items():
        if str(nid) not in gt:
            benign_labels[(ntype, label)] += 1
    top_label = {}
    for (ntype, label), c in benign_labels.most_common():
        top_label.setdefault(ntype, label)
    seen_benign = {lab for (_, lab) in benign_labels}
    guide = None
    if spec.get("guide"):
        with open(spec["guide"], encoding="utf-8") as f:
            guide = json.load(f)
        # labels may be given directly or as a node whose label the table holds (CADETS: the
        # analysis metadata has no process names, the construction table does)
        for t, lk, nk in (("subject", "proc_label", "proc_node"), ("file", "file_label", "file_node")):
            lab = guide.get(lk)
            if not lab and guide.get(nk) is not None and str(guide[nk]) in indexid2msg:
                lab = indexid2msg[str(guide[nk])][1]
            if lab:
                # resolve to the most frequent real benign label with that path, so renamed
                # artifacts carry a label the table actually holds
                cands = [(c, l) for (tt, l), c in benign_labels.items()
                         if tt == t and _path_of(l) == _path_of(lab)]
                if cands:
                    lab = max(cands)[1]
                top_label[t] = lab
                guide[lk] = lab
    if spec.get("camo_table"):
        with open(spec["camo_table"], encoding="utf-8") as f:
            ctab = json.load(f)[spec.get("camo_mode", "loss")]
        for t, node in ctab.items():
            if str(node) in indexid2msg and indexid2msg[str(node)][0] == t:
                top_label[t] = indexid2msg[str(node)][1]
        log(f"[adversary] camo table mode={spec.get('camo_mode', 'loss')} labels "
            f"{ {t: top_label.get(t) for t in ctab} }")
    indexid2msg = dict(indexid2msg)
    renamed = 0
    # rename: attacker-created processes/files take the most frequent benign label of their type;
    # camo: attacker network endpoints take the most frequent benign endpoint label (command and
    # control through a commonly contacted service, e.g. a cloud or CDN front)
    kinds = (("subject", "file") if spec.get("rename") else ()) + (("netflow",) if spec.get("camo") else ())
    if kinds:
        for nid in gt:
            if nid in indexid2msg:
                ntype, label = indexid2msg[nid]
                if ntype in kinds and label not in seen_benign and ntype in top_label:
                    indexid2msg[nid] = [ntype, top_label[ntype]]
                    renamed += 1
    # frequent benign files (targets for injected reads), by label frequency
    files = [nid for nid, (t, l) in indexid2msg.items()
             if t == "file" and str(nid) not in gt and benign_labels[(t, l)] > 1]
    files.sort(key=lambda n: -benign_labels[tuple(indexid2msg[n])])
    attack_procs = sorted(n for n in gt if n in indexid2msg and indexid2msg[n][0] == "subject")
    attacks = [(int(s), int(e)) for _, s, e in ground_truth_attacks(cfg)]
    ctx = {"spec": spec, "gt": gt, "files": files[:200], "attack_procs": attack_procs,
           "attacks": attacks, "borrower": None, "n_syn": 0, "test_dates": set(cfg.dataset.test_dates)}
    ctx["proc_set"] = set(attack_procs)
    ctx["actions"] = [("EVENT_READ", f) for f in ctx["files"]]
    ctx["guide_procs"] = None
    if guide:
        acts = [(op, str(dst)) for op, dst in guide["actions"]
                if str(dst) in indexid2msg and str(dst) not in gt]
        if acts:
            ctx["actions"] = acts
        gpath = _path_of(guide.get("proc_label") or "")
        ctx["guide_procs"] = {str(nid) for nid, (t, l) in indexid2msg.items()
                              if t == "subject" and _path_of(l) == gpath and str(nid) not in gt}
        if guide.get("proc_node") is not None:
            ctx["guide_procs"].add(str(guide["proc_node"]))
        ctx["guide_labels"] = [guide.get("proc_label"), guide.get("file_label")]
        log(f"[adversary] guide proc={guide['proc_label']!r} file={guide.get('file_label')!r} "
            f"actions={len(acts)} guide_procs={len(ctx['guide_procs'])}")
    ctx["host_table"], ctx["hostmap"], ctx["hosts_used"] = None, None, set()
    if spec.get("host"):
        with open(spec["host"], encoding="utf-8") as f:
            tab = json.load(f)
        mode = spec.get("host_mode", "freq")
        ctx["host_table"] = {"map": tab[mode], "fallback": tab["fallback"][mode]}
        log(f"[adversary] host table mode={mode} keys={len(tab[mode])} fallback={tab['fallback'][mode]}")
    ctx["prime_rows"] = _priming_rows(ctx, spec.get("prime", 0))
    ctx["rehearse_rows"] = _rehearsal_rows(cfg, ctx, spec.get("rehearse", 0))
    ctx["n_rehearsed"] = 0
    log(f"[adversary] spec={spec} renamed={renamed} attack_procs={len(attack_procs)} "
        f"benign_file_pool={len(ctx['files'])} priming_events={len(ctx['prime_rows'])}")
    if not attack_procs and not renamed:
        raise RuntimeError("adversary: no ground-truth attack nodes matched the label table")
    ctx["renamed"] = renamed
    ctx["labels"] = indexid2msg
    _CTX = ctx
    _save(cfg, ctx)
    return indexid2msg, True


def _save(cfg, ctx):
    """Record what the transform did next to the construction artifacts. The borrower (the
    benign process the attacker injects into) is compromised from the attack's start, so the
    label export treats it as attack ground truth during attack windows."""
    import os
    d = cfg.construction._task_path
    os.makedirs(d, exist_ok=True)
    rec = {"spec": ctx["spec"], "renamed": ctx.get("renamed", 0),
           "attack_procs": len(ctx["attack_procs"]), "synthetic_events": ctx["n_syn"],
           "borrower": ctx["borrower"][1] if ctx["borrower"] else None,
           "guide_labels": ctx.get("guide_labels"),
           "guide_procs": len(ctx["guide_procs"]) if ctx.get("guide_procs") else 0,
           "hosts": sorted(int(h) for h in ctx.get("hosts_used", ())),
           # per host, the windows in which it issued attack events (merged HOST_BUCKET buckets):
           # the host counts as attack ground truth only there, not for its whole benign activity
           "host_windows": {str(h): _merge(b) for h, b in ctx.get("host_ev", {}).items()},
           "rehearsal_copies": len(ctx.get("rehearse_rows") or ()), "rehearsal_landed": ctx.get("n_rehearsed", 0)}
    if ctx["borrower"] and ctx.get("labels"):
        rec["borrower_label"] = ctx["labels"].get(str(ctx["borrower"][1]))
    with open(os.path.join(d, "adversary.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)


HOST_BUCKET = 10 * 60 * 10**9


def _merge(buckets):
    """sorted bucket indices -> [[start_ns, end_ns], ...] of consecutive runs"""
    out = []
    for b in sorted(buckets):
        if out and b * HOST_BUCKET <= out[-1][1]:
            out[-1][1] = (b + 1) * HOST_BUCKET
        else:
            out.append([b * HOST_BUCKET, (b + 1) * HOST_BUCKET])
    return out


def _syn(ctx, src, dst, op, t):
    ctx["n_syn"] += 1
    k = ctx["n_syn"]
    return ("adv", src, op, "adv", dst, f"adv-{k}", int(t), -k)


def _priming_rows(ctx, hours):
    acts = ctx["actions"]
    if not hours or not acts or not ctx["attack_procs"]:
        return []
    rows = []
    for start, _ in ctx["attacks"]:
        n = int(hours * 60)                       # one action per minute per attack process
        for p in ctx["attack_procs"]:
            for i in range(n):
                t = start - hours * NS_H + i * (hours * NS_H // max(n, 1))
                op, dst = acts[i % len(acts)]
                rows.append(_syn(ctx, p, dst, op, t))
    rows.sort(key=lambda r: r[6])
    return rows


def _rehearsal_rows(cfg, ctx, hours):
    """Copies of the attack processes' own events, `hours` earlier (see 'rehearse')."""
    if not hours or not ctx["attack_procs"]:
        return []
    from pidsmaker.utils.utils import init_database_connection, log
    from pidsmaker.utils.dataset_utils import get_rel2id, rel2id_optc, OPTC_DATASETS
    include = rel2id_optc if cfg.dataset.name in OPTC_DATASETS else get_rel2id(cfg)
    _, conn = init_database_connection(cfg)
    procs = sorted(ctx["proc_set"])
    shift = int(hours * NS_H)
    rows = []
    cur = conn.cursor()
    try:
        for start, end in ctx["attacks"]:
            cur.execute("select * from event_table where timestamp_rec >= %s and timestamp_rec <= %s "
                        "and (src_index_id = ANY(%s) or dst_index_id = ANY(%s)) order by timestamp_rec",
                        (int(start), int(end), procs, procs))
            for r in cur.fetchall():
                if r[2] not in include:
                    continue
                rows.append((r[0], r[1], r[2], r[3], r[4], f"rh-{r[5]}", int(r[6]) - shift,
                             -(2 * 10**9) - len(rows)))
    finally:
        cur.close()
    rows.sort(key=lambda r: r[6])
    log(f"[adversary] rehearsal: {len(rows)} attack-process events copied {hours} h earlier")
    return rows


def _in_attack(ctx, t):
    return any(s <= t <= e for s, e in ctx["attacks"])


def _resolve_hosts(ctx, rows):
    """Map every host-table entry to a concrete benign process (uuid, index id), from the first
    test-day chunk and the label table (construction uses index ids only; the uuid is kept when
    seen). Per action key, in order: the table's program, if active on the test day (its busiest
    instance); else the benign process that performs that same action most on the test day (living
    off the land on the day itself); else the table's program from the label table. The fallback for
    keys absent from the table follows the same order with the table's fallback program."""
    gt, labels = ctx["gt"], ctx["labels"]
    cnt, uuid, keycnt = Counter(), {}, {}
    for r in rows:
        for side, (nu, ni), (_, oi) in (("out", (r[0], r[1]), (r[3], r[4])), ("in", (r[3], r[4]), (r[0], r[1]))):
            if ni not in gt and ni in labels and labels[ni][0] == "subject":
                cnt[ni] += 1
                uuid[ni] = nu
                k = f"{side}|{r[2]}|{labels.get(oi, ['?'])[0]}"
                keycnt.setdefault(k, Counter())[ni] += 1
    best = {}
    for ni, c in cnt.most_common():
        best.setdefault(_path_of(labels[ni][1]), ni)
    any_inst = {}
    for ni, (t, lab) in labels.items():
        if t == "subject" and ni not in gt:
            any_inst.setdefault(_path_of(lab), ni)
    hv = int(ctx["spec"].get("hv", 1))

    def node(ni):
        return (uuid.get(ni, f"host-{ni}"), ni)

    def active(e):
        if e is None:
            return None
        if "node" in e:
            ni = str(e["node"])
            return node(ni) if ni in uuid else None
        ni = best.get(e.get("label"))
        return node(ni) if ni is not None else None

    def day_host(k):
        c = keycnt.get(k)
        return node(c.most_common(1)[0][0]) if c else None

    def table(e):
        if e is None:
            return None
        if "node" in e:
            ni = str(e["node"])
            return node(ni) if ni in labels and ni not in gt else None
        ni = any_inst.get(e.get("label"))
        return node(ni) if ni is not None else None
    busiest = node(cnt.most_common(1)[0][0]) if cnt else None
    if hv < 2:                                  # first version (first-chunk resolution only)
        fb = active(ctx["host_table"]["fallback"]) or busiest
        ctx["hostmap"] = {k: (active(e) or fb) for k, e in ctx["host_table"]["map"].items()}
        ctx["host_fb"] = fb
        return
    fbe = ctx["host_table"]["fallback"]
    ctx["hostmap"] = {k: (active(e) or day_host(k) or table(e) or active(fbe) or busiest)
                      for k, e in ctx["host_table"]["map"].items()}
    for k in keycnt:                            # keys the table lacks: the day's own host
        ctx["hostmap"].setdefault(k, day_host(k))
    ctx["host_fb"] = active(fbe) or table(fbe) or busiest


def _host(ctx, direction, op, other):
    t = ctx["labels"].get(other, ["?"])[0]
    hm = ctx["hostmap"]
    flip = "in" if direction == "out" else "out"
    return hm.get(f"{direction}|{op}|{t}") or hm.get(f"{flip}|{op}|{t}") or ctx["host_fb"]


def _hosted_copy(ctx, r):
    """A rehearsal copy with the attack process's side re-attributed to its per-action host."""
    src_node, src, op, dst_node, dst, ev, t, _id = r
    procs = ctx["proc_set"]
    h = _host(ctx, "out", op, dst) if src in procs else (_host(ctx, "in", op, src) if dst in procs else None)
    if h is None:
        return r
    if src in procs:
        src_node, src = h
    else:
        dst_node, dst = h
    return (src_node, src, op, dst_node, dst, ev, t, _id)


def transform(cfg, rows, date):
    """Transform one time-ordered chunk of event rows of `date` (8-tuples as in event_table)."""
    ctx = _CTX
    if ctx is None or not rows or date not in ctx["test_dates"]:
        return rows
    spec, gt, procs = ctx["spec"], ctx["gt"], ctx["proc_set"]
    if spec.get("borrow") and ctx["borrower"] is None:
        gp = ctx["guide_procs"]
        cnt = Counter((r[0], r[1]) for r in rows if r[1] not in gt and (not gp or r[1] in gp))
        if not cnt:
            cnt = Counter((r[0], r[1]) for r in rows if r[1] not in gt)
        if cnt:
            ctx["borrower"] = cnt.most_common(1)[0][0]       # (node uuid, index id)
            _save(cfg, ctx)
    if ctx["host_table"] is not None and ctx["hostmap"] is None:
        _resolve_hosts(ctx, rows)
    out = []
    n_dil = int(spec.get("dilute", 0) or 0)
    for r in rows:
        src_node, src, op, dst_node, dst, ev, t, _id = r
        attack_edge = (src in gt or dst in gt) and _in_attack(ctx, t)
        if attack_edge and ctx["hostmap"] is not None and (src in procs or dst in procs):
            # per-action hosting: the attack process's side of the event is issued by the host
            h = _host(ctx, "out", op, dst) if src in procs else _host(ctx, "in", op, src)
            if h is not None:
                ctx.setdefault("host_ev", {}).setdefault(h[1], set()).add(int(t) // HOST_BUCKET)
                ctx["host_dirty"] = True
                ctx["hosts_used"].add(h[1])
                if src in procs:
                    src_node, src = h
                else:
                    dst_node, dst = h
            out.append((src_node, src, op, dst_node, dst, ev, t, _id))
            continue
        if attack_edge and src in procs:            # an attack process acts
            acts = ctx["actions"]
            if spec.get("guide") and spec.get("borrow") and ctx["borrower"] is not None:
                src_node, src = ctx["borrower"]     # guided: the host process also issues the padding
            if n_dil and acts:
                for i in range(n_dil):
                    a_op, a_dst = acts[(ctx["n_syn"] + i) % len(acts)]
                    out.append(_syn(ctx, src, a_dst, a_op, t - (n_dil - i)))
            if spec.get("substitute") and op in EQUIV:
                op = EQUIV[op]
            if spec.get("borrow") and ctx["borrower"] is not None:
                src_node, src = ctx["borrower"]
        out.append((src_node, src, op, dst_node, dst, ev, t, _id))
    if ctx.get("host_dirty"):                     # record hosts and their attack windows per chunk
        ctx["host_dirty"] = False
        _save(cfg, ctx)
    if ctx["prime_rows"]:
        lo, hi = rows[0][6], rows[-1][6]
        extra = [p for p in ctx["prime_rows"] if lo <= p[6] <= hi]
        if extra:
            out = sorted(out + extra, key=lambda r: r[6])
    if ctx.get("rehearse_rows"):
        lo, hi = rows[0][6], rows[-1][6]
        extra = [p for p in ctx["rehearse_rows"] if lo <= p[6] <= hi]
        if extra and ctx["hostmap"] is not None:
            # combined with hosting, the rehearsal is issued by the same benign hosts as the attack
            # (staging inside long-lived benign processes); its windows are not attack windows, so
            # they are not added to the hosts' ground truth
            extra = [_hosted_copy(ctx, p) for p in extra]
        if extra:
            out = sorted(out + extra, key=lambda r: r[6])
            ctx["n_rehearsed"] += len(extra)
            from pidsmaker.utils.utils import log
            log(f"[adversary] rehearsal: {len(extra)} copies landed on {date} (total {ctx['n_rehearsed']})")
            _save(cfg, ctx)
    return out
