# GOV-IFRS17

A Governance-First Agentic AI Framework for IFRS 17 Actuarial Reporting with Auditability and Human Override Controls.

## Overview

GOV-IFRS17 is a research prototype developed as part of a proposal to the SOA Research Institute Actuarial Innovation and Technology Program. It implements a 10-agent Python pipeline for IFRS 17 actuarial workflows, with a dedicated Governance Override Layer that enforces ASOP-mapped, machine-readable governance constraints directly inside agentic AI execution logic.

## Repository Contents

| File | Description |
|------|-------------|
| gov_ifrs17_agent_pipeline.py | Full 10-agent pipeline: computation, governance override, and reporting layers |
| gov_ifrs17_synthetic_generator.py | Synthetic IFRS 17 dataset generator calibrated from IRA Kenya aggregate statistics |
| gov_ifrs17_synthetic_panel.csv | Generated panel dataset: 30 fictional insurers x 4 years x contract-group level |

## Framework Architecture

- **Computation Layer** (Agents 1-7): Fully deterministic IFRS 17 calculations covering data validation, model selection (PAA/GMM/VFA), cash flows, discounting, risk adjustment, CSM, and onerous contract detection
- **Governance Layer** (Agents 8-9): ASOP-mapped override engine and machine-readable audit trail
- **Reporting Layer** (Agent 10): Disclosure and regulatory report generator

## Data

Synthetic dataset calibrated from IRA Kenya Annual Insurance Industry Statistics (2020-2024), publicly available from the Insurance Regulatory Authority of Kenya. All parameters are documented in the generator script.

## Standards Alignment

IFRS 17 paragraphs 37-39, 47-52, B119-B136 | ASOP 23 | ASOP 41 | ASOP 56

## Author

Jeniffer Atetwe Nasike
BSc Actuarial Science | OTHM Level 7 Diploma in Risk Management
Actuarial Assistant | MSc Data Science Candidate, University of East London
jeniffernasike@gmail.com

## License

MIT License
