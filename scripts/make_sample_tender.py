"""Generate a SYNTHETIC sample tender PDF (fictional organisation, fictional numbers)
so the app can be tried without a real tender.  Run: python scripts/make_sample_tender.py
"""
from pathlib import Path

import pymupdf as fitz

PAGES = [
    """NOTICE INVITING TENDER (NIT)
Tender Title: Construction of Two-Lane Bypass Road at Greenfield Town
Tender Reference No.: GDA/PWD/2026/045
Issuing Organization: Greenfield Development Authority, Public Works Department
Location of Work: Greenfield Town, Sample District, Sample State
Description: Sealed bids are invited from eligible contractors for construction of a
12 km two-lane bypass road including culverts, drainage and road furniture.
Estimated cost: Rs. 48 crore. Period of completion: 18 months.
Date of publication of tender: 01 March 2026.""",
    """IMPORTANT DATES
Pre-bid meeting: 15 March 2026 at 11:00 AM at the Authority's conference room.
Last date for submission of clarification queries: 18 March 2026.
Last date and time for submission of bids: 10 April 2026 up to 3:00 PM.
Date of opening of technical bids: 11 April 2026 at 11:00 AM.
Late bids will not be accepted under any circumstances.""",
    """ELIGIBILITY CRITERIA
1. The bidder must be a registered company or partnership firm with at least 5 years
of existence and must hold valid GST and PAN registration.
2. The bidder must have completed at least two similar road works of value not less
than Rs. 20 crore each in the last 7 years, at least one for a Government agency.
3. The bidder must hold a valid Class-A contractor licence and ISO 9001 certification.
4. Newly established firms (less than 5 years) are not eligible to bid.
5. Bidders blacklisted by any Government department are ineligible.""",
    """FINANCIAL REQUIREMENTS
1. Minimum average annual turnover of Rs. 24 crore in the last three financial years.
2. Net worth of the bidder must be positive in the last financial year.
3. Earnest Money Deposit (EMD): Rs. 96,00,000 (Rupees Ninety Six Lakh) in the form of
a bank guarantee or demand draft, valid for 180 days from the bid due date.
4. Cost of tender document: Rs. 25,000, non-refundable.
5. Performance bank guarantee of 5% of contract value is required from the successful bidder.""",
    """TECHNICAL REQUIREMENTS
1. The bidder must own or have firm commitment for: 2 hot mix plants, 3 motor graders,
4 vibratory rollers and 1 paver finisher.
2. A qualified Project Manager (B.E. Civil with 10 years' experience) must be deployed.
3. Materials shall conform to MoRTH specifications, 5th revision.
4. A quality control laboratory must be established at site.""",
    """DOCUMENTS TO BE SUBMITTED
a) Certificate of incorporation or partnership deed, GST and PAN copies.
b) Audited financial statements and CA-certified turnover certificate for the last 3 years.
c) Completion certificates for similar works issued by the client.
d) Valid contractor licence and ISO 9001 certificate.
e) Power of attorney for the authorised signatory and EMD instrument.
Bids with missing documents will be treated as non-responsive and rejected.""",
    """GENERAL CONDITIONS OF CONTRACT
Liquidated damages of 0.5% of contract value per week of delay, subject to a maximum of 10%.
Payment will be made on monthly running bills within 30 days of certification.
The Authority may reject any bid without assigning reasons.
Grounds for disqualification include submission of false information, failure to submit
EMD, and failure to meet any eligibility criterion.""",
]

out = Path(__file__).resolve().parent.parent / "sample_documents" / "sample_tender_synthetic.pdf"
doc = fitz.open()
for text in PAGES:
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(56, 56, 540, 780), text, fontsize=11.5, lineheight=1.4)
doc.save(out)
print("wrote", out)
