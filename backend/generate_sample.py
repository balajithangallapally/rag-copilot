from pathlib import Path
import fitz  # PyMuPDF

OUTPUT_PATH = Path(__file__).resolve().parent / "static" / "uploads" / "Enterprise_SaaS_Agreement.pdf"

PAGES = [
    (
        "ENTERPRISE SAAS & CLOUD SERVICES AGREEMENT",
        """Agreement ID: ESA-2026-0842
Effective Date: January 15, 2026
Between: NimbusCloud Systems Inc. ("Provider") and Acme Global Corp ("Customer")

1. SCOPE OF SERVICES AND SUBSCRIPTION TERM
Provider agrees to deliver the NimbusCloud Enterprise Analytics Platform, including real-time telemetry ingestion, automated anomaly detection, and dedicated API endpoints, under an Annual Enterprise Subscription.

1.1 Initial Term and Renewal
The Initial Subscription Term shall be thirty-six (36) months commencing on the Effective Date. Thereafter, this Agreement shall automatically renew for successive twelve (12) month periods unless either party provides written notice of non-renewal at least sixty (60) days prior to the end of the then-current term.

1.2 Authorized Users and Usage Limits
Customer is granted a non-exclusive, non-transferable license for up to 500 Named Enterprise Users and 100 Terabytes of active cloud storage. Overage usage shall be billed quarterly at $18.00 per additional Terabyte per month.""",
    ),
    (
        "2. SERVICE LEVEL AGREEMENT (SLA) & UPTIME PENALTIES",
        """2.1 Monthly Uptime Commitment
Provider guarantees a Monthly Uptime Percentage of at least 99.95% for all production API endpoints and web dashboards, excluding Scheduled Maintenance windows (not to exceed 4 hours per month between 02:00 and 06:00 UTC on Sundays).

2.2 SLA Service Credits and Penalties
If Provider fails to meet the 99.95% Monthly Uptime Percentage in any calendar month, Customer shall be eligible to receive SLA Service Credits applied to the next invoice according to the following schedule:
- Uptime between 99.90% and 99.94%: 10% credit of the monthly subscription fee.
- Uptime between 99.00% and 99.89%: 25% credit of the monthly subscription fee.
- Uptime below 99.00%: 50% credit of the monthly subscription fee.

2.3 Chronic Outage Termination Right
If Monthly Uptime falls below 99.00% for three (3) consecutive calendar months, Customer may terminate this Agreement for cause upon fifteen (15) days written notice and receive a pro-rata refund of all prepaid, unused subscription fees.""",
    ),
    (
        "3. DATA SECURITY & BREACH NOTIFICATION TIMELINES",
        """3.1 Security Controls and Encryption
Provider shall maintain SOC 2 Type II and ISO 27001 certifications throughout the Subscription Term. All Customer Data shall be encrypted at rest using AES-256 and in transit using TLS 1.3 or higher.

3.2 Data Breach Notification Timeline
In the event of a confirmed Security Incident or unauthorized disclosure of Customer Data, Provider shall:
(a) Notify Customer's designated Security Officer via email and telephone within twenty-four (24) hours of confirming the breach.
(b) Deliver a preliminary root-cause analysis and scope assessment within seventy-two (72) hours of initial notification.
(c) Provide daily remediation updates until the vulnerability is fully contained and verified by an independent forensic auditor.

3.3 Data Residency and Deletion
Customer Data shall remain hosted exclusively within US-East and EU-Central regions. Upon termination, Provider shall permanently purge all Customer Data within thirty (30) days and issue a signed Certificate of Destruction.""",
    ),
    (
        "4. TERMINATION FEES & LIMITATION OF LIABILITY",
        """4.1 Early Termination Without Cause
Customer may terminate this Agreement for convenience prior to the expiration of the Initial Term upon ninety (90) days prior written notice, subject to an Early Termination Fee equal to fifty percent (50%) of the remaining unpaid subscription fees for the remainder of the Initial Term.

4.2 Limitation of Liability Cap
EXCEPT FOR INDEMNIFICATION OBLIGATIONS, GROSS NEGLIGENCE, OR WILLFUL MISCONDUCT, EACH PARTY'S AGGREGATE CUMULATIVE LIABILITY ARISING OUT OF OR RELATED TO THIS AGREEMENT SHALL NOT EXCEED THE TOTAL SUBSCRIPTION FEES PAID BY CUSTOMER IN THE TWELVE (12) MONTHS IMMEDIATELY PRECEDING THE EVENT GIVING RISE TO LIABILITY (CAPPED AT $250,000 USD FOR STANDARD TIER CLAIMS).

4.3 Super-Cap for Data Breaches
For claims arising directly from Provider's breach of Section 3 (Data Security & Breach Notification), Provider's maximum aggregate liability shall be increased to three times (3x) the annual subscription fees paid, up to a maximum of $1,500,000 USD.""",
    ),
]


def generate() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()

    for idx, (heading, body) in enumerate(PAGES, start=1):
        page = doc.new_page(width=612, height=792)  # US Letter
        rect = fitz.Rect(54, 54, 558, 738)

        header_text = f"{heading}\n{'=' * 58}\n\n{body}\n\n\nPage {idx} of {len(PAGES)}  |  NimbusCloud Systems Inc. Confidential"
        page.insert_textbox(
            rect,
            header_text,
            fontsize=11,
            fontname="helv",
            lineheight=1.45,
            color=(0.1, 0.12, 0.16),
        )

    doc.save(str(OUTPUT_PATH))
    doc.close()
    print(f"Generated demo PDF at: {OUTPUT_PATH}")


if __name__ == "__main__":
    generate()
