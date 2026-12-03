# -*- coding: utf-8 -*-
"""当前账号与逐页状态。"""
import json
import sys

sys.path.insert(0, ".")
from msq_auto.api import get_account, load_token, read_page  # noqa: E402

token = load_token("msq_auto/.msq_token.json")
acct = get_account(token)
cur = read_page(token, 3892, 2, 1491)
rows = []
for p in cur.get("page_state_list") or []:
    rows.append({k: p.get(k) for k in ("pageCount", "pageProofreadState", "pageApproveState",
                                       "proofreadId", "proofreadName", "approveId", "approveName")
                 if k in p})
out = {"account_id": acct.get("id"), "account_name": acct.get("name") or acct.get("username"),
       "page_states": rows}
with open("work/account_probe.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("written", len(rows))
