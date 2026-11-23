"""Generate the demo knowledge base and gold query set.

The committed JSONL files in examples/ are produced by this script, so the demo
is reproducible rather than a mysterious blob:

    python benchmarks/make_examples.py

Every gold id points at the document that actually answers the query; the query
text deliberately paraphrases in some cases and quotes exact identifiers in
others, because that is what real query logs look like.
"""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"

DOCS: list[tuple[str, str, str]] = [
    (
        "refund-window",
        "Refund window and eligibility",
        """## Refund window
A self-serve subscription can be refunded in full within 14 days of the charge date, as long as the workspace has not consumed more than 10,000 API credits. After 14 days the charge is non-refundable but can be credited toward an annual plan.

## How to request a refund
Open Billing -> Invoices, select the invoice and press Request refund. The button only appears while the invoice is in the paid state and the refund window is open. Refunds are issued to the original payment method and settle in three to five business days.

## Exceptions
Enterprise contracts with a signed order form follow the terms of that order form, which may extend the window to 30 days. Refunds for annual prepayments are prorated by unused whole months and carry a 5 percent administrative fee.""",
    ),
    (
        "refund-method",
        "Where refunds are paid back to",
        """## Original payment method
Refunds always return to the payment instrument that paid the invoice. A card payment is refunded to the same card, an ACH transfer to the same bank account, and a wire payment requires bank details from the finance contact on the account.

## Store credit alternative
If the card has expired, support can issue store credit instead. Store credit never expires, applies to any invoice, and can be combined with a credit card. Ask for it explicitly, because it cannot be converted back into a cash refund.""",
    ),
    (
        "invoice-late-fee",
        "Late payment fees and dunning",
        """## Dunning schedule
Invoices are due on receipt. We retry a failed payment on day 3, 7 and 14. On day 21 the workspace moves to read-only mode: the dashboard loads, the API answers with HTTP 402 and webhooks stop.

## Late fee
A 1.5 percent monthly late fee applies to invoices more than 30 days past due. The fee is waived once if you contact billing support before the day 21 lock.""",
    ),
    (
        "payment-methods",
        "Accepted payment methods",
        """## Cards and transfers
We accept Visa, Mastercard, American Express and China UnionPay cards, plus ACH in the United States, SEPA direct debit in the euro zone and wire transfer for invoices above 5,000 USD.

## Purchase orders
Purchase orders are supported on the Business and Enterprise plans. Upload the PO number when you create the invoice; the invoice PDF then carries both the PO number and the tax identifier.""",
    ),
    (
        "vat-tax-id",
        "VAT and tax identifiers",
        """## Adding a tax id
Add your VAT or GST identifier under Billing -> Tax details before the invoice is issued. Once an invoice is finalised the identifier cannot be added retroactively; a credit note and a re-issued invoice are required.

## Reverse charge
EU business customers with a valid VAT id are invoiced with the reverse charge mechanism and no VAT is added. Validation runs against the VIES service at invoice time and once more on the first of each month.""",
    ),
    (
        "plan-limits",
        "Plan quotas and overage",
        """## Included quota
Starter includes 100,000 API credits per month and 10 seats. Business includes 2,000,000 credits and 50 seats. Enterprise quotas are set in the order form.

## Overage
Overage is billed at 0.40 USD per 1,000 credits on Business and is reported on the invoice as a separate line. You can cap overage in Billing -> Limits; when the cap is reached requests return HTTP 429 until the next cycle.""",
    ),
    (
        "seat-management",
        "Adding and removing seats",
        """## Seat changes
Seats can be added at any time and are prorated to the day. Removing a seat does not generate a refund; the seat stays available until the end of the billing period and the user is downgraded to view-only access immediately.

## Seat types
Full seats can write data, viewer seats are read-only and are free on Business. Service accounts consume a seat and cannot log in interactively; they authenticate with an API key only.""",
    ),
    (
        "billing-contact",
        "Changing the billing contact",
        """## Who receives invoices
Invoices go to the billing email on the workspace, not to the workspace owner. Update it under Settings -> Billing contact. Only an owner or an admin with the billing permission can change it.

## Finance portal
Enterprise customers can invite a finance user who sees invoices and tax documents but no usage data or API keys. That role is called Billing viewer.""",
    ),
    (
        "account-recovery",
        "Locked out of your account",
        """## Password reset
Use the Forgot password link on the sign-in page. The reset link is valid for 30 minutes and works once. If the email never arrives, check spam, then ask an admin of the same workspace to send an invitation again.

## Lost second factor
If you lost the authenticator app, use one of the ten recovery codes generated at enrolment. Without codes, an admin can reset the second factor from Team -> Members -> Reset MFA. Without an admin, support needs a video call and a signed statement.""",
    ),
    (
        "mfa-enforcement",
        "Enforcing multi-factor authentication",
        """## Policy
Owners can require MFA for every member under Security -> Authentication. Enforcement applies at the next sign-in and never breaks an active session. Members without MFA are prompted, not locked out.

## Exemptions
Service accounts and SCIM-provisioned accounts are exempt because they have no interactive login. Exemptions are listed in the policy page so auditors can see them.""",
    ),
    (
        "password-policy",
        "Password requirements",
        """## Rules
Passwords need at least 12 characters and are checked against a breached-password list. There is no forced rotation: rotation is optional and available under profile settings. Reusing any of the last five passwords is blocked.

## Session lifetime
Interactive sessions last 12 hours by default. Owners can shorten this to one hour on the Enterprise plan; the setting is under Security -> Sessions.""",
    ),
    (
        "sso-saml",
        "Setting up SAML single sign-on",
        """## Prerequisites
SAML SSO is available on Business and Enterprise. You need the IdP metadata URL or XML file, and you must verify the workspace domain first under Security -> Domains.

## Setup steps
Create a SAML app in your identity provider, paste our ACS URL and entity id, map the email and display name attributes, then upload the metadata in Security -> SSO. Use the Test connection button before enabling enforcement, because enabling without a successful test locks out every member.

## Just-in-time provisioning
With JIT provisioning enabled, a first successful SAML login creates the member with the default role you choose. Role assignment from SAML groups requires SCIM.""",
    ),
    (
        "sso-scim",
        "SCIM provisioning and deprovisioning",
        """## What SCIM does
SCIM keeps users and groups in sync with your identity provider. Creating a user in the IdP creates a member here; disabling the user in the IdP deactivates the member and revokes all sessions and API keys within 60 seconds.

## Token rotation
The SCIM bearer token is shown once. Rotate it from Security -> SCIM, then update the IdP within the overlap window of 24 hours, after which the old token stops working.""",
    ),
    (
        "sso-troubleshooting",
        "SAML login errors",
        """## Clock skew
An assertion outside its validity window fails with clock_skew. Keep the IdP and the browser within five minutes of UTC; assertions are accepted with 60 seconds of leeway.

## Audience mismatch
The error invalid_audience means the entity id configured in the IdP does not match the one shown in our SSO page. Copy it again, including any trailing slash.

## Missing attribute
missing_email means the NameID or the mapped email attribute is empty. Map a stable, non-empty attribute; email changes break the link to the existing member.""",
    ),
    (
        "rbac-roles",
        "Roles and permissions",
        """## Built-in roles
Owner, admin, editor, viewer and billing viewer are built in. Owners can delete the workspace; admins manage members and settings; editors write data; viewers read; billing viewers only see invoices.

## Custom roles
Enterprise plans can define custom roles from a permission list. Permissions are additive and there is no deny rule, so a role with api:write also needs data:read to be useful.""",
    ),
    (
        "api-keys",
        "Creating and rotating API keys",
        """## Key lifecycle
API keys are created under Settings -> API keys and shown once. Each key has a name, a role and an optional expiry of up to 365 days. Keys inherit the permissions of their role, not of the person who created them.

## Rotation
Create the new key, deploy it, then revoke the old one. Revocation is immediate and cannot be undone. Every key use is recorded in the audit log with the key name and source IP.""",
    ),
    (
        "api-auth",
        "Authenticating API requests",
        """## Header
Send the key in the Authorization header as a bearer token: Authorization: Bearer rl_live_xxx. Keys sent in the query string are rejected so they cannot leak through proxies and access logs.

## Errors
401 means a missing or revoked key. 403 means the key is valid but the role lacks the scope. Both responses include a request id that support can trace.""",
    ),
    (
        "api-rate-limits",
        "API rate limits",
        """## Limit
Each workspace gets 600 requests per minute per region, with a burst bucket of 100. Limits are per workspace, not per key, so a runaway script affects every integration.

## Headers
Every response carries X-RateLimit-Limit, X-RateLimit-Remaining and X-RateLimit-Reset. A 429 includes Retry-After in seconds. Honour it with jittered exponential backoff starting at 250 ms.

## Raising the limit
Business and Enterprise can request a higher limit through support with expected requests per second and peak concurrency.""",
    ),
    (
        "api-errors",
        "API error codes",
        """## Common codes
invalid_request means a malformed body or a missing field; the response points at the offending JSON path. not_found means the id does not exist or is outside your workspace. conflict means a unique constraint, for example a duplicate external id. internal means retry with backoff after reading the request id.

## Idempotency
POST requests accept an Idempotency-Key header. Replaying the same key within 24 hours returns the original response instead of creating a second object, which makes retries safe.""",
    ),
    (
        "api-pagination",
        "Pagination and cursors",
        """## Cursor pagination
List endpoints return up to 100 items and a next_cursor. Pass cursor on the next call. Cursors are opaque, expire after 15 minutes and are stable across inserts, which avoids the duplicates that offset pagination produces.

## Total counts
Pass include_total=true to get a count, but counts are approximate above 100,000 rows and cost extra latency.""",
    ),
    (
        "webhooks-setup",
        "Receiving webhooks",
        """## Endpoint requirements
Register an HTTPS endpoint under Settings -> Webhooks. It must answer with a 2xx within five seconds; anything else, including a 3xx, counts as a failure.

## Retries
A failed delivery is retried seven times with exponential backoff from 10 seconds to 6 hours. After the seventh failure the endpoint is disabled and the owner is emailed. Deliveries are at least once, so deduplicate on the event id.""",
    ),
    (
        "webhooks-signature",
        "Verifying webhook signatures",
        """## Signature header
Each delivery carries X-RL-Signature: t=<unix seconds>,v1=<hex hmac>. Compute HMAC-SHA256 over the string timestamp.body with your endpoint secret, then compare with a timing-safe function.

## Replay protection
Reject a timestamp older than five minutes. During secret rotation both the old and the new signature are sent in a comma separated v1 list, so verify against either for the overlap window.""",
    ),
    (
        "webhooks-events",
        "Webhook event types",
        """## Event catalogue
invoice.paid, invoice.payment_failed, refund.created, member.invited, member.deactivated, key.revoked and usage.threshold_reached are emitted today. Event names never change meaning; new fields are additive.

## Ordering
Event order is not guaranteed across event types. Use the occurred_at field and the sequence number on the resource to rebuild the correct order.""",
    ),
    (
        "data-retention",
        "Data retention periods",
        """## Defaults
Raw API payloads are kept for 30 days, request logs for 90 days and aggregated metrics for 25 months. Deleted records stay in a recoverable bin for 30 days and are then removed from primary storage.

## Configuration
Enterprise can extend raw retention to 400 days. Retention cannot be shortened below the billing period, because invoices must remain reproducible.""",
    ),
    (
        "gdpr-deletion",
        "GDPR erasure requests",
        """## Process
A data subject can ask for erasure. Support files a ticket with the verified request; deletion runs within 30 days and produces a signed certificate. Backups are purged on the next 35-day cycle.

## What is kept
We keep invoices and tax records for the legally required period even after erasure, because tax law overrides the erasure request. Those records contain billing contact details only, never usage payloads.""",
    ),
    (
        "data-export",
        "Exporting your data",
        """## Bulk export
Owners can request a workspace export under Settings -> Export. The job produces newline-delimited JSON plus a CSV per table and a manifest with row counts and checksums. Links are signed and valid for 72 hours.

## Scheduling
Enterprise can schedule a nightly export to an S3 bucket using a cross-account role. The role needs s3:PutObject only; no read permission is requested.""",
    ),
    (
        "backups-restore",
        "Backups and point-in-time restore",
        """## Schedule
Full backups run nightly and are kept for 35 days. Write-ahead logs are archived continuously, which gives point-in-time restore to any second in the last seven days.

## Restore
Self-serve restore is available on Business and Enterprise from Settings -> Backups. A restore creates a new workspace rather than overwriting the current one, so you can compare before cutting over. Typical restore time is 20 minutes per 10 GB.""",
    ),
    (
        "sla-uptime",
        "Uptime SLA and credits",
        """## Commitment
Business commits to 99.9 percent monthly availability and Enterprise to 99.95 percent, measured per region excluding scheduled maintenance announced 72 hours in advance.

## Service credits
Below the commitment you can claim 10 percent of the monthly fee for each full 0.1 point of shortfall, capped at 50 percent. Claims must be filed within 30 days with the incident ids.""",
    ),
    (
        "status-incidents",
        "Incident communication",
        """## Severity levels
SEV1 is a full regional outage, SEV2 is degraded core functionality, SEV3 is a single feature or a workaround exists. SEV1 and SEV2 get a status page update within 15 minutes and every 30 minutes afterwards.

## Postmortems
Every SEV1 gets a public postmortem within five business days with a timeline, root cause, blast radius and follow-up actions with owners.""",
    ),
    (
        "support-hours",
        "Support hours and channels",
        """## Hours
Email and in-app chat are staffed 24 hours a day on Enterprise, 06:00 to 22:00 UTC on Business and business hours in your region on Starter. The status page is the only channel during a regional incident.

## Response targets
First response targets are 1 hour for SEV1, 4 hours for SEV2, one business day for SEV3 on Business. Enterprise targets are contractual and listed in the order form.""",
    ),
    (
        "support-escalation",
        "Escalating a support ticket",
        """## When to escalate
Escalate when a first response target is missed, when a SEV1 is not acknowledged, or when the business impact changes materially. Reply on the ticket with the word escalate and the impact, then use the on-call phone number in your welcome pack.

## What happens
An escalation pages the support duty manager, who owns the ticket until it is resolved and posts an update every hour.""",
    ),
    (
        "trial-guide",
        "Starting a free trial",
        """## Trial scope
A trial gives 14 days and 50,000 API credits on the Business feature set, with no card required. Trials cannot be extended, but you can convert early and the unused trial days are added as prorated credit.

## Limits
Trial workspaces are limited to three seats and cannot enable SSO or SCIM. Data created during the trial is kept for 30 days after it ends.""",
    ),
    (
        "onboarding-checklist",
        "Onboarding checklist",
        """## First hour
Create the workspace, invite an admin, connect your identity provider, create one API key per environment and register a webhook endpoint. Enable MFA enforcement before inviting the wider team.

## First week
Import historical data, set budget caps, invite viewers, and configure the audit log export if you have a SIEM.""",
    ),
    (
        "integrations-slack",
        "Slack integration",
        """## What it does
The Slack app posts incident alerts and invoice events to a channel and lets members search the knowledge base with a slash command. It requests chat:write and commands scopes only.

## Installing
Install from Settings -> Integrations, choose a channel, then authorise. The installer must be an admin; the resulting bot token is stored encrypted and never shown again.""",
    ),
    (
        "integrations-jira",
        "Jira integration",
        """## Two-way sync
Link a Jira project and map our incident severity to a Jira priority. Status changes flow both ways within one minute. The integration uses OAuth 2.0 and requests the write:issue scope only.

## Field mapping
Custom fields must be created in Jira before mapping; unmapped required fields cause the sync to fail with a clear error naming the field.""",
    ),
    (
        "integrations-salesforce",
        "Salesforce integration",
        """## Data flow
The Salesforce connector syncs accounts, contacts and subscription statuses into the workspace so usage can be attributed to the right account. It is read-only on the Salesforce side.

## Refresh
A full sync runs nightly and an incremental one every 15 minutes using the Salesforce change data feed. Deleted Salesforce records are marked inactive, never hard deleted, so historical usage stays attributable.""",
    ),
    (
        "audit-log",
        "Audit log",
        """## Coverage
Every authentication, permission change, key creation or revocation, export, restore and billing change is recorded with actor, IP, user agent, target and timestamp. Records are immutable.

## Streaming
Enterprise can stream the audit log to a webhook or an S3 bucket within 60 seconds. Retention mirrors your data retention setting and is at least 400 days on Enterprise.""",
    ),
    (
        "ip-allowlist",
        "IP allowlisting",
        """## Enabling
Admins can restrict dashboard and API access to a list of CIDR ranges under Security -> Network. Enabling allowlisting from an IP outside the list locks you out, so add your current address first; the UI shows it.

## Bypass
Support access and status checks use dedicated ranges that can be exempted. Exemptions are logged in the audit log.""",
    ),
    (
        "region-selection",
        "Choosing a data region",
        """## Available regions
Workspaces can be created in us-east-1, eu-central-1 and ap-southeast-1. Data never leaves the chosen region, including backups, and support access is brokered through that region.

## Migration
Changing region requires a new workspace and an export/import. Cross-region replication is deliberately not offered because it would break the residency guarantee.""",
    ),
    (
        "mobile-app",
        "Mobile app",
        """## Platforms
The iOS and Android apps support viewing dashboards, approving refunds and receiving push alerts for incidents. They require the same MFA as the web app and store tokens in the platform keychain.

## Offline
The apps cache the last 50 alerts for offline reading. They never cache invoice PDFs because those contain tax identifiers.""",
    ),
    (
        "desktop-cli",
        "Command line tool",
        """## Install
Install the CLI with pip install rag-lite-cli, then run rag-lite auth login. The login flow opens a browser and writes a short-lived token to the OS keyring; tokens are never written to disk in plain text.

## Scripting
Commands accept --json for stable machine-readable output. Exit codes are 0 success, 1 gate failed, 2 usage error, so CI can distinguish a bad flag from a real finding.""",
    ),
    (
        "search-syntax",
        "Search syntax",
        """## Operators
The search box supports quoted phrases, minus for exclusion and site: for scoped search inside one section. Operators are case sensitive; bare words are lowercased and stemmed.

## Ranking
Results are ranked with a BM25 variant that boosts titles and fresh documents. If you need to see why a document ranked, use the explain view in the search results menu.""",
    ),
    (
        "usage-reports",
        "Usage reports",
        """## Views
The usage page breaks credits down by endpoint, key and day, with a comparison against the previous period. Reports can be scheduled to email a CSV weekly.

## Attribution
Credits are attributed to the API key, then to the workspace member who owns that key. Rotating a key keeps historical attribution because keys are versioned internally.""",
    ),
    (
        "budget-alerts",
        "Budget alerts",
        """## Thresholds
Set a monthly budget and up to five alert thresholds. Alerts fire at 50, 80, 100 and 120 percent by default and notify billing contacts by email and optionally Slack.

## Hard stop
A budget can be marked as hard stop. When reached, writes return HTTP 402 until the budget is raised or the cycle resets. Reads keep working so you can diagnose.""",
    ),
    (
        "change-plan",
        "Changing your plan",
        """## Upgrades
Upgrades take effect immediately and are prorated at the day level; the invoice for the difference is issued the same day. New limits are available within a minute.

## Downgrades
Downgrades take effect at the end of the current period. If current usage exceeds the lower plan, you must delete data or buy overage before the change is accepted.""",
    ),
    (
        "cancel-account",
        "Cancelling a workspace",
        """## Steps
Owners can cancel under Settings -> Danger zone. Cancellation stops billing at the end of the paid period and disables the API immediately after that period. Data is retained for 30 days and then deleted.

## Reactivation
Within the 30-day window an owner can reactivate by signing in and confirming; billing resumes on the same plan with no setup fee.""",
    ),
    (
        "workspace-transfer",
        "Transferring workspace ownership",
        """## Process
The current owner selects a new owner from Team -> Members -> Transfer ownership. The new owner must accept within seven days, must have MFA enabled, and must be an admin for at least 24 hours.

## What changes
Ownership transfers billing responsibility and the legal contact. API keys, webhooks and data are untouched.""",
    ),
    (
        "data-import",
        "Importing historical data",
        """## Formats
Import newline-delimited JSON, CSV or Parquet up to 50 GB per job. Upload to the signed URL from Settings -> Import, then map columns to fields and choose an external id strategy.

## Validation
Rows are validated against the destination schema and rejected rows are written to a rejects file with the row number and reason. The job reports counts for imported, skipped and rejected rows.""",
    ),
    (
        "model-context",
        "Building retrieval context for LLM prompts",
        """## Why chunking matters
An LLM prompt can only see the chunks you retrieve, so chunk size and overlap change answer quality more than the choice of similarity function. Measure recall@k before switching models.

## Recommended defaults
Start with markdown-aware chunking at 512 characters and 64 overlap, BM25 for identifier-heavy corpora, and hybrid fusion when queries mix natural language with ids.""",
    ),
    (
        "rag-evaluation",
        "Evaluating retrieval before shipping",
        """## Gold sets
Build 20 to 50 queries with the document ids that actually answer them. Keep the gold set out of the tuning loop; tune on a dev split and report on a held-out one.

## Metrics
Recall@k answers whether the answer is reachable, MRR answers how high it ranks, and nDCG weights the whole ranking. Latency and index size are part of the quality budget, not separate concerns.""",
    ),
    (
        "embedding-choice",
        "Choosing between sparse and dense retrieval",
        """## Sparse strengths
Sparse lexical retrieval such as BM25 is unbeatable on exact identifiers, error codes, product names and rare tokens, and it needs no model weights or GPU.

## Dense strengths
Dense retrieval handles paraphrase and synonyms that share no tokens. The cost is an encoder, an index that must be rebuilt on model changes, and much harder debugging.

## Hybrid
Fusing both with reciprocal rank fusion usually beats either alone, at the cost of two indexes and two latency budgets.""",
    ),
    (
        "hybrid-fusion",
        "How reciprocal rank fusion works",
        """## Formula
RRF scores a document with the sum over retrievers of 1 divided by (k plus rank), where k is usually 60. Only ranks are used, so the unbounded scale of BM25 and the bounded cosine range do not need to be calibrated.

## When to use weighting
Weighted fusion needs min-max normalisation inside the candidate pool. It can beat RRF when one retriever is clearly stronger, but the weights are corpus specific and must be tuned on a dev set.""",
    ),
    (
        "chunk-overlap",
        "Picking chunk size and overlap",
        """## Size tradeoffs
Small chunks (256 to 384 characters) sharpen precision but split answers across boundaries. Large chunks (768 to 1024) keep context but dilute the score with irrelevant sentences.

## Overlap
Overlap of 10 to 20 percent of the chunk size recovers answers cut by a boundary. More overlap increases index size and latency because the same sentence can then be retrieved several times.""",
    ),
    (
        "search-analytics",
        "Search analytics and click logs",
        """## What is tracked
Queries, zero-result queries, result clicks and time to first click are recorded with a hashed user id. Click data is used to build evaluation sets, never to train a model on personal data.

## Improving the gold set
Export the top zero-result queries weekly and add the missing documents to the knowledge base. This is usually a content gap, not a ranking bug.""",
    ),
    (
        "accessibility",
        "Accessibility commitment",
        """## Standard
The dashboard targets WCAG 2.2 level AA. Tables have row headers, charts have text alternatives, and focus order follows reading order. Colour is never the only signal.

## Reporting
Report accessibility issues through support with the page URL and the assistive technology used; those tickets are routed to the design system team.""",
    ),
    (
        "security-certifications",
        "Security certifications",
        """## Certifications
SOC 2 Type II is renewed annually, ISO 27001 is certified, and a GDPR data processing addendum is available for signature. Penetration test summaries are shared under NDA.

## Vulnerability disclosure
Security reports go to the address in SECURITY.md. We acknowledge within two business days and aim to fix critical issues within 30 days.""",
    ),
    (
        "incident-response",
        "Customer-facing incident response",
        """## Timeline
Detection, triage, mitigation and resolution are separate phases. The status page is updated at every phase change for SEV1 and SEV2 incidents.

## Blameless review
Reviews focus on systems and incentives, not individuals. The action items have owners and dates and are tracked publicly on the status page for SEV1 incidents.""",
    ),
    (
        "product-roadmap",
        "Where to send product feedback",
        """## Feedback loop
Post feedback in the in-app feedback widget or the community forum. Every item is tagged by area and reviewed weekly by product managers.

## Visibility
The public roadmap shows committed, in-progress and shipped items with a quarterly horizon. It deliberately does not show speculative work, so absence is not a no.""",
    ),
]

QUERIES: list[tuple[str, str, list[str]]] = [
    ("q01", "how long do I have to ask for a refund", ["refund-window"]),
    ("q02", "can I get store credit instead of a card refund", ["refund-method"]),
    ("q03", "when is the late fee applied to an unpaid invoice", ["invoice-late-fee"]),
    ("q04", "do you accept purchase orders", ["payment-methods"]),
    ("q05", "how do I add my VAT id to the invoice", ["vat-tax-id"]),
    ("q06", "what happens when I exceed my API credits", ["plan-limits"]),
    ("q07", "how are seats prorated when I add a user", ["seat-management"]),
    ("q08", "who receives the invoice email", ["billing-contact"]),
    ("q09", "I lost my phone and cannot use the authenticator app", ["account-recovery"]),
    ("q10", "can an owner require MFA for everyone", ["mfa-enforcement"]),
    ("q11", "what is the minimum password length", ["password-policy"]),
    ("q12", "configure SAML with Okta", ["sso-saml", "sso-troubleshooting"]),
    ("q13", "disable a user in the identity provider and revoke their API keys", ["sso-scim"]),
    ("q14", "SAML login fails with invalid_audience", ["sso-troubleshooting"]),
    ("q15", "which role can delete the workspace", ["rbac-roles"]),
    ("q16", "rotate an API key without downtime", ["api-keys", "api-auth"]),
    ("q17", "what are the rate limits per minute", ["api-rate-limits"]),
    ("q18", "make retries safe with idempotency", ["api-errors"]),
    ("q19", "how do cursors avoid duplicate rows", ["api-pagination"]),
    ("q20", "why are webhooks disabled after repeated failures", ["webhooks-setup"]),
    ("q21", "verify the HMAC signature on a webhook", ["webhooks-signature"]),
    ("q22", "how long do you keep raw API payloads", ["data-retention"]),
    ("q23", "GDPR right to erasure request", ["gdpr-deletion"]),
    ("q24", "restore the workspace to a point in time", ["backups-restore"]),
    ("q25", "what is the uptime SLA and how do service credits work", ["sla-uptime"]),
    ("q26", "escalate a support ticket that missed the response target", ["support-escalation"]),
    ("q27", "is there a free trial and how many credits", ["trial-guide"]),
    ("q28", "stream the audit log to S3", ["audit-log"]),
    ("q29", "keep data inside the EU region", ["region-selection"]),
    ("q30", "budget hard stop returns HTTP 402", ["budget-alerts"]),
    ("q31", "downgrade the plan when usage is too high", ["change-plan"]),
    ("q32", "cancel and reactivate the workspace", ["cancel-account"]),
    ("q33", "search syntax for an exact phrase", ["search-syntax"]),
    ("q34", "what chunk size should I use for RAG", ["chunk-overlap", "model-context"]),
    ("q35", "compare BM25 and dense retrieval", ["embedding-choice"]),
    ("q36", "how does reciprocal rank fusion score documents", ["hybrid-fusion"]),
    ("q37", "recall at k versus MRR", ["rag-evaluation"]),
    ("q38", "which certifications do you have", ["security-certifications"]),
    ("q39", "import a large Parquet file", ["data-import"]),
    ("q40", "rotate the SCIM bearer token", ["sso-scim"]),
]


def write_jsonl(path: pathlib.Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_holdout(path: pathlib.Path, rows: list[dict]) -> None:
    write_jsonl(path, rows)


def main() -> None:
    docs = [
        {"id": doc_id, "title": title, "text": text}
        for doc_id, title, text in DOCS
    ]
    queries = [
        {"id": qid, "text": text, "gold": gold}
        for qid, text, gold in QUERIES
    ]
    write_jsonl(EXAMPLES / "docs.jsonl", docs)
    write_jsonl(EXAMPLES / "queries.jsonl", queries)
    ids = [doc["id"] for doc in docs]
    assert len(ids) == len(set(ids)), "duplicate document ids"
    known = set(ids)
    for query in queries:
        for gold in query["gold"]:
            assert gold in known, query["id"] + " -> " + gold
    chars = sum(len(doc["text"]) for doc in docs)
    print(
        "wrote " + str(len(docs)) + " docs (" + str(chars) + " chars) and "
        + str(len(queries)) + " queries to " + str(EXAMPLES)
    )


if __name__ == "__main__":
    main()
