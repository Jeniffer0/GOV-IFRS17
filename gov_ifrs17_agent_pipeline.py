"""
GOV-IFRS17: Agentic AI Pipeline for IFRS 17 Actuarial Reporting
Research Prototype — SOA Research Institute Proposal
Author: Jeniffer Atetwe Nasike

Architecture: 10-agent pipeline across 3 layers
  Computation Layer : Agents 1-7 (deterministic)
  Governance Layer  : Agents 8-9 (override + audit trail)
  Reporting Layer   : Agent 10  (disclosure generation)

All financial calculations are fully deterministic.
LLM components restricted to Agent 10 narrative only.
"""

import json
import uuid
import datetime
import numpy as np
import pandas as pd
from dataclasses import dataclass, field, asdict
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ContractGroup:
    contract_group_id: str
    insurer_id: str
    year: int
    line_of_business: str
    gross_premium: float
    reinsurance_ceded: float
    coverage_period_yrs: float
    raw_claims_ratio: float  # from data

@dataclass
class IFRS17Output:
    contract_group_id: str
    measurement_model: str = ""
    net_premium: float = 0.0
    incurred_claims: float = 0.0
    discount_rate: float = 0.0
    bel: float = 0.0
    risk_adjustment: float = 0.0
    csm: float = 0.0
    loss_component: float = 0.0
    lrc: float = 0.0
    is_onerous: bool = False
    validation_flags: list = field(default_factory=list)
    governance_status: str = "PENDING"   # PENDING / APPROVED / BLOCKED / ESCALATED
    actuary_signature: Optional[str] = None

@dataclass
class AuditEntry:
    timestamp: str
    agent_id: str
    contract_group_id: str
    action: str
    input_summary: dict
    output_summary: dict
    governance_rule: Optional[str] = None
    asop_reference: Optional[str] = None
    escalation_reason: Optional[str] = None

# ─────────────────────────────────────────────────────────────────────────────
# AGENT 9: AUDIT TRAIL RECORDER (initialised first, used by all agents)
# ─────────────────────────────────────────────────────────────────────────────

class AuditTrailRecorder:
    """
    Agent 9: Records every agent decision, input, output, and governance event.
    Machine-readable. Designed for regulatory examination.
    ASOP 56 compliant model documentation.
    """
    def __init__(self):
        self.trail: list[AuditEntry] = []

    def log(self, agent_id, contract_group_id, action, input_summary,
            output_summary, governance_rule=None, asop_reference=None,
            escalation_reason=None):
        entry = AuditEntry(
            timestamp=datetime.datetime.utcnow().isoformat() + "Z",
            agent_id=agent_id,
            contract_group_id=contract_group_id,
            action=action,
            input_summary=input_summary,
            output_summary=output_summary,
            governance_rule=governance_rule,
            asop_reference=asop_reference,
            escalation_reason=escalation_reason,
        )
        self.trail.append(entry)

    def to_dataframe(self):
        return pd.DataFrame([asdict(e) for e in self.trail])

    def export_json(self, path):
        with open(path, "w") as f:
            json.dump([asdict(e) for e in self.trail], f, indent=2)
        print(f"Audit trail exported: {path}")

# ─────────────────────────────────────────────────────────────────────────────
# COMPUTATION LAYER: AGENTS 1-7
# ─────────────────────────────────────────────────────────────────────────────

class Agent1_DataValidation:
    """
    Agent 1: Data Extraction and Validation
    ASOP 23 (Data Quality): validates completeness, range, consistency.
    Flags anomalies for escalation before any calculation begins.
    """
    AGENT_ID = "AGT-01-DATA-VALIDATION"
    REQUIRED_FIELDS = ["contract_group_id", "insurer_id", "year",
                       "line_of_business", "gross_premium",
                       "reinsurance_ceded", "coverage_period_yrs",
                       "raw_claims_ratio"]
    VALID_LOB = ["Motor Private", "Motor Commercial", "Medical",
                 "Fire Industrial", "Fire Domestic", "Engineering",
                 "Liability", "Marine", "Personal Accident",
                 "Theft", "Workmen Comp", "Miscellaneous"]

    def __init__(self, audit: AuditTrailRecorder):
        self.audit = audit

    def validate(self, cg: ContractGroup) -> tuple[bool, list[str]]:
        flags = []
        if cg.gross_premium <= 0:
            flags.append("GROSS_PREMIUM_NON_POSITIVE")
        if not (0 <= cg.reinsurance_ceded < cg.gross_premium):
            flags.append("REINSURANCE_OUT_OF_RANGE")
        if cg.coverage_period_yrs <= 0:
            flags.append("COVERAGE_PERIOD_INVALID")
        if cg.line_of_business not in self.VALID_LOB:
            flags.append(f"UNKNOWN_LOB: {cg.line_of_business}")
        if not (0 <= cg.raw_claims_ratio <= 3.0):
            flags.append(f"CLAIMS_RATIO_EXTREME: {cg.raw_claims_ratio:.2f}")

        is_valid = len(flags) == 0
        self.audit.log(
            agent_id=self.AGENT_ID,
            contract_group_id=cg.contract_group_id,
            action="DATA_VALIDATION",
            input_summary={"gross_premium": cg.gross_premium,
                           "lob": cg.line_of_business,
                           "coverage_period": cg.coverage_period_yrs},
            output_summary={"valid": is_valid, "flags": flags},
            asop_reference="ASOP 23 - Data Quality"
        )
        return is_valid, flags


class Agent2_ModelSelector:
    """
    Agent 2: IFRS 17 Model Selector
    Assigns PAA, GMM, or VFA based on IFRS 17 paragraphs B119-B136.
    PAA: coverage period <= 1 year and no significant financing component.
    VFA: unit-linked / with-profits (not applicable for Kenyan general insurance).
    """
    AGENT_ID = "AGT-02-MODEL-SELECTOR"

    def __init__(self, audit: AuditTrailRecorder):
        self.audit = audit

    def select(self, cg: ContractGroup) -> str:
        if cg.coverage_period_yrs <= 1.0:
            model = "PAA"
            rationale = "Coverage period <= 1 year; PAA eligibility confirmed per IFRS 17 B119"
        else:
            model = "GMM"
            rationale = "Coverage period > 1 year; General Measurement Model applied per IFRS 17 B136"

        self.audit.log(
            agent_id=self.AGENT_ID,
            contract_group_id=cg.contract_group_id,
            action="MODEL_SELECTION",
            input_summary={"coverage_period_yrs": cg.coverage_period_yrs,
                           "lob": cg.line_of_business},
            output_summary={"model": model, "rationale": rationale},
            asop_reference="IFRS 17 B119-B136"
        )
        return model


class Agent3_CashFlowCalculator:
    """
    Agent 3: Fulfillment Cash Flow Calculator
    Computes net premium and expected incurred claims.
    Fully deterministic. No LLM involved.
    """
    AGENT_ID = "AGT-03-CASHFLOW-CALCULATOR"

    def __init__(self, audit: AuditTrailRecorder):
        self.audit = audit

    def calculate(self, cg: ContractGroup, output: IFRS17Output):
        output.net_premium = cg.gross_premium - cg.reinsurance_ceded
        output.incurred_claims = output.net_premium * cg.raw_claims_ratio

        self.audit.log(
            agent_id=self.AGENT_ID,
            contract_group_id=cg.contract_group_id,
            action="CASHFLOW_CALCULATION",
            input_summary={"gross_premium": cg.gross_premium,
                           "reinsurance_ceded": cg.reinsurance_ceded,
                           "claims_ratio": cg.raw_claims_ratio},
            output_summary={"net_premium": round(output.net_premium, 2),
                            "incurred_claims": round(output.incurred_claims, 2)},
            asop_reference="IFRS 17 paragraphs 33-35"
        )


class Agent4_DiscountingEngine:
    """
    Agent 4: Discounting Engine
    Applies yield curve discount rate to project BEL.
    Discount rate calibrated from NSE Kenya government bond yield curve.
    Top-down approach per IFRS 17 paragraph 36.
    """
    AGENT_ID = "AGT-04-DISCOUNTING-ENGINE"
    BASE_DISCOUNT_RATE = 0.135  # NSE proxy 2024

    def __init__(self, audit: AuditTrailRecorder, discount_rate=None):
        self.audit = audit
        self.discount_rate = discount_rate or self.BASE_DISCOUNT_RATE

    def discount(self, cg: ContractGroup, output: IFRS17Output):
        output.discount_rate = self.discount_rate
        mid_point = cg.coverage_period_yrs / 2
        discount_factor = 1 / ((1 + self.discount_rate) ** mid_point)
        bel_ratio = 0.65  # industry average BEL/NEP
        output.bel = output.net_premium * bel_ratio * discount_factor

        self.audit.log(
            agent_id=self.AGENT_ID,
            contract_group_id=cg.contract_group_id,
            action="DISCOUNTING",
            input_summary={"net_premium": output.net_premium,
                           "discount_rate": self.discount_rate,
                           "coverage_period": cg.coverage_period_yrs},
            output_summary={"bel": round(output.bel, 2),
                            "discount_factor": round(discount_factor, 6)},
            asop_reference="IFRS 17 paragraph 36 - Top-down approach"
        )


class Agent5_RiskAdjustment:
    """
    Agent 5: Risk Adjustment Calculator
    Cost of Capital method (CoC = 6%) per IFRS 17 paragraphs 37-39.
    RA = BEL * CoC * duration_factor
    """
    AGENT_ID = "AGT-05-RISK-ADJUSTMENT"
    COC_RATE = 0.06

    def __init__(self, audit: AuditTrailRecorder):
        self.audit = audit

    def calculate(self, cg: ContractGroup, output: IFRS17Output):
        duration_factor = cg.coverage_period_yrs
        output.risk_adjustment = output.bel * self.COC_RATE * duration_factor

        self.audit.log(
            agent_id=self.AGENT_ID,
            contract_group_id=cg.contract_group_id,
            action="RISK_ADJUSTMENT_CALCULATION",
            input_summary={"bel": output.bel, "coc_rate": self.COC_RATE,
                           "duration": duration_factor},
            output_summary={"risk_adjustment": round(output.risk_adjustment, 2),
                            "ra_to_bel_pct": round(output.risk_adjustment / output.bel * 100, 2)},
            asop_reference="IFRS 17 paragraphs 37-39 - Risk Adjustment"
        )


class Agent6_CSMCalculator:
    """
    Agent 6: CSM and Amortisation Calculator
    CSM = unearned profit at inception for non-onerous GMM contracts.
    PAA contracts: simplified unearned premium approach.
    IFRS 17 paragraphs 38, 43-46.
    """
    AGENT_ID = "AGT-06-CSM-CALCULATOR"

    def __init__(self, audit: AuditTrailRecorder):
        self.audit = audit

    def calculate(self, cg: ContractGroup, output: IFRS17Output):
        if output.measurement_model == "GMM" and not output.is_onerous:
            expected_profit_margin = 0.12
            output.csm = output.bel * expected_profit_margin
            amort_rate = 1 / cg.coverage_period_yrs
            csm_amortised = output.csm * amort_rate
        elif output.measurement_model == "PAA":
            output.csm = 0.0
            csm_amortised = 0.0
        else:
            output.csm = 0.0
            csm_amortised = 0.0

        self.audit.log(
            agent_id=self.AGENT_ID,
            contract_group_id=cg.contract_group_id,
            action="CSM_CALCULATION",
            input_summary={"model": output.measurement_model,
                           "is_onerous": output.is_onerous,
                           "bel": output.bel},
            output_summary={"csm": round(output.csm, 2),
                            "csm_amortised_this_period": round(csm_amortised, 2)},
            asop_reference="IFRS 17 paragraphs 38, 43-46"
        )


class Agent7_OnerousContractDetector:
    """
    Agent 7: Onerous Contract Detector
    Detects loss-making groups per IFRS 17 paragraphs 47-52.
    Triggers Loss Component recognition.
    Escalates to Governance Layer when concentration > threshold.
    """
    AGENT_ID = "AGT-07-ONEROUS-DETECTOR"
    CLAIMS_RATIO_THRESHOLD = 1.0
    ONEROUS_CONCENTRATION_THRESHOLD = 0.40  # governance trigger

    def __init__(self, audit: AuditTrailRecorder):
        self.audit = audit

    def detect(self, cg: ContractGroup, output: IFRS17Output) -> bool:
        is_onerous = (
            cg.raw_claims_ratio >= self.CLAIMS_RATIO_THRESHOLD
            or (output.net_premium - output.bel - output.risk_adjustment) < 0
        )
        output.is_onerous = is_onerous
        if is_onerous:
            output.loss_component = max(
                0.0,
                abs(output.net_premium - output.bel - output.risk_adjustment) * 0.30
            )
        output.lrc = output.bel + output.risk_adjustment + output.csm

        self.audit.log(
            agent_id=self.AGENT_ID,
            contract_group_id=cg.contract_group_id,
            action="ONEROUS_CONTRACT_DETECTION",
            input_summary={"claims_ratio": cg.raw_claims_ratio,
                           "net_premium": output.net_premium,
                           "bel": output.bel, "ra": output.risk_adjustment},
            output_summary={"is_onerous": is_onerous,
                            "loss_component": round(output.loss_component, 2),
                            "lrc": round(output.lrc, 2)},
            asop_reference="IFRS 17 paragraphs 47-52"
        )
        return is_onerous

# ─────────────────────────────────────────────────────────────────────────────
# GOVERNANCE LAYER: AGENT 8
# ─────────────────────────────────────────────────────────────────────────────

class Agent8_GovernanceOverride:
    """
    Agent 8: Governance Override Engine — THE CORE RESEARCH CONTRIBUTION
    
    Formalises ASOP-mapped, machine-readable governance constraints
    embedded directly in agentic AI execution logic.
    
    Three intervention classes:
      ADVISORY   : flags for review, pipeline proceeds
      BLOCKING   : halts pipeline, requires human resolution
      SIGNATURE  : requires authorised actuary sign-off before proceeding
    
    Each rule maps to a specific IFRS 17 paragraph or ASOP standard.
    """
    AGENT_ID = "AGT-08-GOVERNANCE-OVERRIDE"

    GOVERNANCE_RULES = [
        {
            "rule_id": "GOV-001",
            "name": "Extreme Claims Ratio",
            "description": "Claims ratio > 150%: potential data error or catastrophic event",
            "threshold": 1.50,
            "field": "raw_claims_ratio",
            "intervention": "BLOCKING",
            "asop": "ASOP 23 - Data Quality; IFRS 17 paragraph 47",
        },
        {
            "rule_id": "GOV-002",
            "name": "High RA/BEL Ratio",
            "description": "Risk Adjustment > 20% of BEL: unusually high uncertainty",
            "threshold": 0.20,
            "field": "ra_to_bel_ratio",
            "intervention": "ADVISORY",
            "asop": "IFRS 17 paragraphs 37-39; ASOP 56",
        },
        {
            "rule_id": "GOV-003",
            "name": "Onerous Contract — Loss Component Required",
            "description": "Contract group is onerous: loss component must be recognised",
            "threshold": None,
            "field": "is_onerous",
            "intervention": "ADVISORY",
            "asop": "IFRS 17 paragraphs 47-52",
        },
        {
            "rule_id": "GOV-004",
            "name": "Negative BEL",
            "description": "BEL < 0: mathematically invalid, pipeline must halt",
            "threshold": 0.0,
            "field": "bel",
            "intervention": "BLOCKING",
            "asop": "IFRS 17 paragraph 33; ASOP 56",
        },
        {
            "rule_id": "GOV-005",
            "name": "Large LRC Movement",
            "description": "LRC > 3x net premium: requires actuary signature before release",
            "threshold": 3.0,
            "field": "lrc_to_net_premium_ratio",
            "intervention": "SIGNATURE",
            "asop": "ASOP 41 - Actuarial Communications; ASOP 56",
        },
        {
            "rule_id": "GOV-006",
            "name": "Model Mismatch Warning",
            "description": "GMM applied to coverage period <= 1 year: verify PAA ineligibility",
            "threshold": None,
            "field": "model_mismatch",
            "intervention": "ADVISORY",
            "asop": "IFRS 17 B119-B136",
        },
    ]

    def __init__(self, audit: AuditTrailRecorder):
        self.audit = audit
        self.blocked_count = 0
        self.escalated_count = 0

    def evaluate(self, cg: ContractGroup, output: IFRS17Output) -> IFRS17Output:
        triggered_rules = []
        intervention_class = "APPROVED"

        ra_to_bel = (output.risk_adjustment / output.bel) if output.bel > 0 else 0
        lrc_to_nep = (output.lrc / output.net_premium) if output.net_premium > 0 else 0
        model_mismatch = (output.measurement_model == "GMM" and cg.coverage_period_yrs <= 1.0)

        checks = {
            "raw_claims_ratio": cg.raw_claims_ratio,
            "ra_to_bel_ratio": ra_to_bel,
            "is_onerous": output.is_onerous,
            "bel": output.bel,
            "lrc_to_net_premium_ratio": lrc_to_nep,
            "model_mismatch": model_mismatch,
        }

        for rule in self.GOVERNANCE_RULES:
            triggered = False
            field = rule["field"]
            val = checks.get(field)

            if field == "raw_claims_ratio" and val > rule["threshold"]:
                triggered = True
            elif field == "ra_to_bel_ratio" and val > rule["threshold"]:
                triggered = True
            elif field == "is_onerous" and val:
                triggered = True
            elif field == "bel" and val < rule["threshold"]:
                triggered = True
            elif field == "lrc_to_net_premium_ratio" and val > rule["threshold"]:
                triggered = True
            elif field == "model_mismatch" and val:
                triggered = True

            if triggered:
                triggered_rules.append(rule)
                output.validation_flags.append(rule["rule_id"])
                # Escalate to highest intervention class
                priority = {"ADVISORY": 1, "SIGNATURE": 2, "BLOCKING": 3}
                if priority[rule["intervention"]] > priority.get(intervention_class, 0):
                    intervention_class = rule["intervention"]

        # Apply intervention
        if intervention_class == "BLOCKING":
            output.governance_status = "BLOCKED"
            self.blocked_count += 1
            escalation_msg = (
                f"Pipeline halted. Rules triggered: "
                f"{[r['rule_id'] for r in triggered_rules if r['intervention'] == 'BLOCKING']}. "
                f"Human resolution required before proceeding."
            )
        elif intervention_class == "SIGNATURE":
            output.governance_status = "ESCALATED"
            self.escalated_count += 1
            escalation_msg = (
                f"Actuary signature required. Rule: "
                f"{[r['rule_id'] for r in triggered_rules if r['intervention'] == 'SIGNATURE']}."
            )
        elif triggered_rules:
            output.governance_status = "ADVISORY"
            escalation_msg = f"Advisory flags: {[r['rule_id'] for r in triggered_rules]}"
        else:
            output.governance_status = "APPROVED"
            escalation_msg = None

        self.audit.log(
            agent_id=self.AGENT_ID,
            contract_group_id=cg.contract_group_id,
            action="GOVERNANCE_EVALUATION",
            input_summary={k: round(v, 4) if isinstance(v, float) else v
                           for k, v in checks.items()},
            output_summary={"governance_status": output.governance_status,
                            "rules_triggered": [r["rule_id"] for r in triggered_rules],
                            "intervention_class": intervention_class},
            governance_rule="; ".join([r["rule_id"] for r in triggered_rules]) or None,
            asop_reference="; ".join(set([r["asop"] for r in triggered_rules])) or None,
            escalation_reason=escalation_msg
        )
        return output

    def human_override(self, output: IFRS17Output, actuary_id: str, reason: str) -> IFRS17Output:
        """Authorised actuary signs off on a blocked or escalated output."""
        output.actuary_signature = actuary_id
        output.governance_status = "APPROVED_WITH_OVERRIDE"
        self.audit.log(
            agent_id=self.AGENT_ID,
            contract_group_id=output.contract_group_id,
            action="HUMAN_OVERRIDE",
            input_summary={"previous_status": output.governance_status},
            output_summary={"actuary_id": actuary_id, "reason": reason},
            asop_reference="ASOP 41 - Actuarial Communications"
        )
        return output

# ─────────────────────────────────────────────────────────────────────────────
# REPORTING LAYER: AGENT 10
# ─────────────────────────────────────────────────────────────────────────────

class Agent10_ReportGenerator:
    """
    Agent 10: Disclosure and Regulatory Report Generator
    Generates IFRS 17 disclosure summaries.
    Narrative output is ADVISORY only — requires human review before filing.
    LLM extension planned for Phase 2 of GOV-IFRS17 research.
    """
    AGENT_ID = "AGT-10-REPORT-GENERATOR"

    def __init__(self, audit: AuditTrailRecorder):
        self.audit = audit

    def generate_summary(self, outputs: list[IFRS17Output], year: int, insurer_id: str) -> dict:
        approved = [o for o in outputs if "APPROVED" in o.governance_status]
        blocked = [o for o in outputs if o.governance_status == "BLOCKED"]
        escalated = [o for o in outputs if o.governance_status == "ESCALATED"]

        total_bel = sum(o.bel for o in approved)
        total_ra = sum(o.risk_adjustment for o in approved)
        total_csm = sum(o.csm for o in approved)
        total_lrc = sum(o.lrc for o in approved)
        total_loss = sum(o.loss_component for o in approved)
        onerous_pct = sum(1 for o in approved if o.is_onerous) / max(len(approved), 1) * 100

        report = {
            "insurer_id": insurer_id,
            "reporting_year": year,
            "generated_at": datetime.datetime.utcnow().isoformat() + "Z",
            "governance_summary": {
                "total_contract_groups": len(outputs),
                "approved": len(approved),
                "blocked": len(blocked),
                "escalated": len(escalated),
                "approval_rate_pct": round(len(approved) / max(len(outputs), 1) * 100, 1),
            },
            "ifrs17_disclosures": {
                "total_bel_kes": round(total_bel, 0),
                "total_risk_adjustment_kes": round(total_ra, 0),
                "total_csm_kes": round(total_csm, 0),
                "total_lrc_kes": round(total_lrc, 0),
                "total_loss_component_kes": round(total_loss, 0),
                "onerous_contract_pct": round(onerous_pct, 1),
                "ra_to_bel_pct": round(total_ra / total_bel * 100, 2) if total_bel > 0 else 0,
            },
            "measurement_model_split": {
                "PAA": sum(1 for o in approved if o.measurement_model == "PAA"),
                "GMM": sum(1 for o in approved if o.measurement_model == "GMM"),
            },
            "advisory_note": (
                "This report is generated by GOV-IFRS17 research prototype. "
                "All figures require actuary review and sign-off before regulatory filing. "
                "Blocked and escalated contract groups excluded from totals pending resolution."
            )
        }

        self.audit.log(
            agent_id=self.AGENT_ID,
            contract_group_id="PORTFOLIO_LEVEL",
            action="REPORT_GENERATION",
            input_summary={"n_outputs": len(outputs), "year": year},
            output_summary={"total_lrc": total_lrc, "approved": len(approved)},
            asop_reference="ASOP 41 - Actuarial Communications"
        )
        return report

# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────

class GOV_IFRS17_Pipeline:
    """
    Main orchestrator: runs all 10 agents in sequence for a portfolio.
    """
    def __init__(self, discount_rate=0.135):
        self.audit = AuditTrailRecorder()
        self.agent1 = Agent1_DataValidation(self.audit)
        self.agent2 = Agent2_ModelSelector(self.audit)
        self.agent3 = Agent3_CashFlowCalculator(self.audit)
        self.agent4 = Agent4_DiscountingEngine(self.audit, discount_rate)
        self.agent5 = Agent5_RiskAdjustment(self.audit)
        self.agent6 = Agent6_CSMCalculator(self.audit)
        self.agent7 = Agent7_OnerousContractDetector(self.audit)
        self.agent8 = Agent8_GovernanceOverride(self.audit)
        self.agent10 = Agent10_ReportGenerator(self.audit)

    def process_contract_group(self, cg: ContractGroup) -> IFRS17Output:
        output = IFRS17Output(contract_group_id=cg.contract_group_id)

        # Agent 1: Validate
        is_valid, flags = self.agent1.validate(cg)
        if not is_valid:
            output.validation_flags = flags
            output.governance_status = "BLOCKED"
            return output

        # Agent 2: Select model
        output.measurement_model = self.agent2.select(cg)

        # Agent 3: Cash flows
        self.agent3.calculate(cg, output)

        # Agent 4: Discount / BEL
        self.agent4.discount(cg, output)

        # Agent 5: Risk Adjustment
        self.agent5.calculate(cg, output)

        # Agent 6: CSM
        self.agent6.calculate(cg, output)

        # Agent 7: Onerous detection
        self.agent7.detect(cg, output)

        # Agent 8: Governance override
        output = self.agent8.evaluate(cg, output)

        return output

    def run_portfolio(self, contract_groups: list[ContractGroup],
                      year: int, insurer_id: str) -> tuple[list, dict]:
        outputs = []
        for cg in contract_groups:
            out = self.process_contract_group(cg)
            outputs.append(out)

        # Agent 10: Report
        report = self.agent10.generate_summary(outputs, year, insurer_id)
        return outputs, report

# ─────────────────────────────────────────────────────────────────────────────
# DEMO RUN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("GOV-IFRS17 Pipeline — Research Prototype Demo")
    print("=" * 60)

    # Load synthetic data
    panel = pd.read_csv("/mnt/user-data/outputs/gov_ifrs17_synthetic_panel.csv")
    sample = panel[(panel["insurer_id"] == "INS_009") & (panel["year"] == 2023)].head(50)

    contract_groups = [
        ContractGroup(
            contract_group_id=row["contract_group_id"],
            insurer_id=row["insurer_id"],
            year=int(row["year"]),
            line_of_business=row["line_of_business"],
            gross_premium=row["gross_premium_kes"],
            reinsurance_ceded=row["reinsurance_ceded"],
            coverage_period_yrs=row["coverage_period_yrs"],
            raw_claims_ratio=row["claims_ratio_pct"] / 100,
        )
        for _, row in sample.iterrows()
    ]

    print(f"Processing {len(contract_groups)} contract groups for INS_009 (2023)...")
    pipeline = GOV_IFRS17_Pipeline(discount_rate=0.135)
    outputs, report = pipeline.run_portfolio(contract_groups, 2023, "INS_009")

    print(f"\nGovernance Summary:")
    gs = report["governance_summary"]
    print(f"  Total groups:    {gs['total_contract_groups']}")
    print(f"  Approved:        {gs['approved']}")
    print(f"  Blocked:         {gs['blocked']}")
    print(f"  Escalated:       {gs['escalated']}")
    print(f"  Approval rate:   {gs['approval_rate_pct']}%")

    print(f"\nIFRS 17 Disclosures (approved groups):")
    d = report["ifrs17_disclosures"]
    print(f"  Total BEL (KES '000):  {d['total_bel_kes']:,.0f}")
    print(f"  Total RA  (KES '000):  {d['total_risk_adjustment_kes']:,.0f}")
    print(f"  Total CSM (KES '000):  {d['total_csm_kes']:,.0f}")
    print(f"  Total LRC (KES '000):  {d['total_lrc_kes']:,.0f}")
    print(f"  RA/BEL ratio:          {d['ra_to_bel_pct']}%")
    print(f"  Onerous contracts:     {d['onerous_contract_pct']}%")

    print(f"\nMeasurement model split: {report['measurement_model_split']}")

    # Export audit trail
    audit_df = pipeline.audit.to_dataframe()
    print(f"\nAudit trail: {len(audit_df)} entries logged")
    pipeline.audit.export_json("/mnt/user-data/outputs/gov_ifrs17_audit_trail.json")
    audit_df.to_csv("/mnt/user-data/outputs/gov_ifrs17_audit_trail.csv", index=False)

    # Save report
    with open("/mnt/user-data/outputs/gov_ifrs17_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\nAll outputs saved.")
    print("\nNote: This is a research prototype.")
    print("All outputs require actuary review before regulatory filing.")
