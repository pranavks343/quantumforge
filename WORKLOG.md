Layer 2 — Paper habit (start now, never stop)
Subscribe to arxiv.org/list/quant-ph/recent. One paper per week, every week. Format in your WORKLOG.md:

Title, authors, link
One paragraph: what they did
One paragraph: why it matters
One sentence: what you'd ask the authors

Start this week. Pick: Kim et al., "Evidence for the utility of quantum computing before fault tolerance" (Nature 2023). It's the paper everyone references in interviews.
Layer 3 — Cross-framework (slot into Phase 3, week 5)
When you reach QML in Phase 3, reimplement one algorithm (your QSVC) in PennyLane. Not all of them. One. This is enough to claim cross-framework fluency in interviews. Use the PennyLane "Quantum kernels" demo as your reference.
Layer 4 — Stim early (slot into Phase 2, parallel with Grover)
The PDF correctly says use Stim for surface codes in Phase 4. But Stim has a learning curve. Install it in week 3 and run the "Getting started with Stim" tutorial. 90 minutes. Then it's a tool you know when you need it.
Layer 5 — Public learning (start at end of Phase 1)
Write blog post #1 after CHSH-on-hardware lands. Title: "Reproducing the CHSH inequality on IBM Marrakesh." 800 words. Post to dev.to or your own site. Three reasons: it sharpens your understanding, it's a CV artifact, and it forces honest reporting of your actual numbers.
Layer 6 — QPU budget reality
Open Plan (10 min/month free) is enough through Phase 2. Phase 4 mitigation will burn it. Three options when you hit the wall:

Pay-as-you-go ($1.60/sec — budget ~$50–100 for Phase 4)
AWS Braket free tier (different hardware vendors, useful for diversity)
Aer noise model with real backend calibration data — 90% as educational, 0% cost

Plan for option 3 as default, options 1–2 as targeted real-hardware runs.