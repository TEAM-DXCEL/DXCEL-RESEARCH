---
{
  "metadata_schema_version": 1,
  "experiment_id": "EXP-171",
  "title": "EXP165 COVERAGE·DEFER 제거 후 수동 관계와 LLM+RAG 관계 비교",
  "performer": null,
  "created_at": "2026-11-19T20:25:35+09:00",
  "design_status": "frozen",
  "objective": "A: EXP165 coverage/defer off, manual37 retained. B: same but RAG47 REPLACES manual; not union61.",
  "change_reason": "COVERAGE/DEFER 제거와 수동 관계 목록의 공개 LLM+RAG 자동 선택 대체를 분리 비교",
  "lineage": {
    "previous_experiment_ids": [
      "EXP-165",
      "EXP-169"
    ],
    "relations": [
      {
        "experiment_id": "EXP-165",
        "condition_id": null,
        "relation_type": "followup",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/protocol.json"
      },
      {
        "experiment_id": "EXP-165",
        "condition_id": null,
        "relation_type": "reuses_dp_statistics",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/protocol.json"
      },
      {
        "experiment_id": "EXP-165",
        "condition_id": null,
        "relation_type": "reuses_outputs",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/protocol.json"
      },
      {
        "experiment_id": "EXP-165",
        "condition_id": null,
        "relation_type": "reuses_code",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/protocol.json"
      },
      {
        "experiment_id": "EXP-165",
        "condition_id": null,
        "relation_type": "reuses_split",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/protocol.json"
      },
      {
        "experiment_id": "EXP-169",
        "condition_id": "RAG_v2",
        "relation_type": "reuses_outputs",
        "evidence_ref": "results/exp169_public_rag_relations/evidence_ids_v2/manual_vs_llm_rag_pairs.json"
      }
    ]
  },
  "changes": [
    {
      "condition_id": "A",
      "parameter": "coverage_strength",
      "before": 0.5,
      "after": 0.0,
      "reason": "Remove coverage score bonus",
      "evidence_ref": "results/exp171_nocov_manual_vs_rag/A/protocol.json"
    },
    {
      "condition_id": "A",
      "parameter": "defer_coverage_annealing",
      "before": true,
      "after": false,
      "reason": "Keep ordinary AIM annealing; remove coverage deferral",
      "evidence_ref": "results/exp171_nocov_manual_vs_rag/A/protocol.json"
    },
    {
      "condition_id": "B",
      "parameter": "coverage_strength",
      "before": 0.5,
      "after": 0.0,
      "reason": "Remove coverage score bonus",
      "evidence_ref": "results/exp171_nocov_manual_vs_rag/B/protocol.json"
    },
    {
      "condition_id": "B",
      "parameter": "defer_coverage_annealing",
      "before": true,
      "after": false,
      "reason": "Keep ordinary AIM annealing; remove coverage deferral",
      "evidence_ref": "results/exp171_nocov_manual_vs_rag/B/protocol.json"
    },
    {
      "condition_id": "B",
      "parameter": "documentation_pairs",
      "before": "manual37",
      "after": "frozen RAG47 replacement",
      "reason": "Evaluate automatic shortlist strategy",
      "evidence_ref": "results/exp169_public_rag_relations/evidence_ids_v2/manual_vs_llm_rag_pairs.json"
    }
  ],
  "datasets": [
    {
      "dataset_id": "acs_mobility_ca",
      "dataset_version": null,
      "split_id": "existing EXP139 baseline split unchanged",
      "split_manifest_ref": "results/exp139_atom_coverage_defer/protocol.json",
      "preprocessing_version": "EXP165 existing DP PrivTree parent release reused"
    },
    {
      "dataset_id": "default_credit",
      "dataset_version": null,
      "split_id": "existing EXP139 baseline split unchanged",
      "split_manifest_ref": "results/exp139_atom_coverage_defer/protocol.json",
      "preprocessing_version": "EXP165 existing DP PrivTree parent release reused"
    },
    {
      "dataset_id": "bank_marketing",
      "dataset_version": null,
      "split_id": "existing EXP139 baseline split unchanged",
      "split_manifest_ref": "results/exp139_atom_coverage_defer/protocol.json",
      "preprocessing_version": "EXP165 existing DP PrivTree parent release reused"
    },
    {
      "dataset_id": "adult",
      "dataset_version": null,
      "split_id": "existing EXP139 baseline split unchanged",
      "split_manifest_ref": "results/exp139_atom_coverage_defer/protocol.json",
      "preprocessing_version": "EXP165 existing DP PrivTree parent release reused"
    },
    {
      "dataset_id": "shoppers",
      "dataset_version": null,
      "split_id": "existing EXP139 baseline split unchanged",
      "split_manifest_ref": "results/exp139_atom_coverage_defer/protocol.json",
      "preprocessing_version": "EXP165 existing DP PrivTree parent release reused"
    },
    {
      "dataset_id": "magic",
      "dataset_version": null,
      "split_id": "existing EXP139 baseline split unchanged",
      "split_manifest_ref": "results/exp139_atom_coverage_defer/protocol.json",
      "preprocessing_version": "EXP165 existing DP PrivTree parent release reused"
    },
    {
      "dataset_id": "california_housing",
      "dataset_version": null,
      "split_id": "existing EXP139 baseline split unchanged",
      "split_manifest_ref": "results/exp139_atom_coverage_defer/protocol.json",
      "preprocessing_version": "EXP165 existing DP PrivTree parent release reused"
    }
  ],
  "conditions": [
    {
      "condition_id": "A_acs_mobility_ca",
      "dataset_id": "acs_mobility_ca",
      "model": "EXP165 ResolutionAIM without COVERAGE/DEFER",
      "implementation_version": "frozen source manifest, no original source edits",
      "config_ref": "results/exp171_nocov_manual_vs_rag/A/protocol.json",
      "planned_parameters": {
        "execution_condition": "A",
        "levels": [
          32,
          16,
          8
        ],
        "late_level": 16,
        "max_model_size": 80,
        "max_iters": 1000,
        "shortlist": "manual37"
      },
      "planned_repetitions": 5,
      "planned_seed_policy": "Independent OS-entropy DP noise; public sampling/decoding1650000+rep; evaluation existing seed=rep",
      "planned_synthetic_rows": 64000,
      "planned_dp": {
        "epsilon": 1,
        "delta": 1e-06,
        "adjacency": "row add/remove"
      }
    },
    {
      "condition_id": "A_default_credit",
      "dataset_id": "default_credit",
      "model": "EXP165 ResolutionAIM without COVERAGE/DEFER",
      "implementation_version": "frozen source manifest, no original source edits",
      "config_ref": "results/exp171_nocov_manual_vs_rag/A/protocol.json",
      "planned_parameters": {
        "execution_condition": "A",
        "levels": [
          32,
          16,
          8
        ],
        "late_level": 16,
        "max_model_size": 80,
        "max_iters": 1000,
        "shortlist": "manual37"
      },
      "planned_repetitions": 5,
      "planned_seed_policy": "Independent OS-entropy DP noise; public sampling/decoding1650000+rep; evaluation existing seed=rep",
      "planned_synthetic_rows": 24000,
      "planned_dp": {
        "epsilon": 1,
        "delta": 1e-06,
        "adjacency": "row add/remove"
      }
    },
    {
      "condition_id": "A_bank_marketing",
      "dataset_id": "bank_marketing",
      "model": "EXP165 ResolutionAIM without COVERAGE/DEFER",
      "implementation_version": "frozen source manifest, no original source edits",
      "config_ref": "results/exp171_nocov_manual_vs_rag/A/protocol.json",
      "planned_parameters": {
        "execution_condition": "A",
        "levels": [
          32,
          16,
          8
        ],
        "late_level": 16,
        "max_model_size": 80,
        "max_iters": 1000,
        "shortlist": "manual37"
      },
      "planned_repetitions": 5,
      "planned_seed_policy": "Independent OS-entropy DP noise; public sampling/decoding1650000+rep; evaluation existing seed=rep",
      "planned_synthetic_rows": 36000,
      "planned_dp": {
        "epsilon": 1,
        "delta": 1e-06,
        "adjacency": "row add/remove"
      }
    },
    {
      "condition_id": "A_adult",
      "dataset_id": "adult",
      "model": "EXP165 ResolutionAIM without COVERAGE/DEFER",
      "implementation_version": "frozen source manifest, no original source edits",
      "config_ref": "results/exp171_nocov_manual_vs_rag/A/protocol.json",
      "planned_parameters": {
        "execution_condition": "A",
        "levels": [
          32,
          16,
          8
        ],
        "late_level": 16,
        "max_model_size": 80,
        "max_iters": 1000,
        "shortlist": "manual37"
      },
      "planned_repetitions": 5,
      "planned_seed_policy": "Independent OS-entropy DP noise; public sampling/decoding1650000+rep; evaluation existing seed=rep",
      "planned_synthetic_rows": 40000,
      "planned_dp": {
        "epsilon": 1,
        "delta": 1e-06,
        "adjacency": "row add/remove"
      }
    },
    {
      "condition_id": "A_shoppers",
      "dataset_id": "shoppers",
      "model": "EXP165 ResolutionAIM without COVERAGE/DEFER",
      "implementation_version": "frozen source manifest, no original source edits",
      "config_ref": "results/exp171_nocov_manual_vs_rag/A/protocol.json",
      "planned_parameters": {
        "execution_condition": "A",
        "levels": [
          32,
          16,
          8
        ],
        "late_level": 16,
        "max_model_size": 80,
        "max_iters": 1000,
        "shortlist": "manual37"
      },
      "planned_repetitions": 5,
      "planned_seed_policy": "Independent OS-entropy DP noise; public sampling/decoding1650000+rep; evaluation existing seed=rep",
      "planned_synthetic_rows": 10000,
      "planned_dp": {
        "epsilon": 1,
        "delta": 1e-06,
        "adjacency": "row add/remove"
      }
    },
    {
      "condition_id": "A_magic",
      "dataset_id": "magic",
      "model": "EXP165 ResolutionAIM without COVERAGE/DEFER",
      "implementation_version": "frozen source manifest, no original source edits",
      "config_ref": "results/exp171_nocov_manual_vs_rag/A/protocol.json",
      "planned_parameters": {
        "execution_condition": "A",
        "levels": [
          32,
          16,
          8
        ],
        "late_level": 16,
        "max_model_size": 80,
        "max_iters": 1000,
        "shortlist": "manual37"
      },
      "planned_repetitions": 5,
      "planned_seed_policy": "Independent OS-entropy DP noise; public sampling/decoding1650000+rep; evaluation existing seed=rep",
      "planned_synthetic_rows": 15000,
      "planned_dp": {
        "epsilon": 1,
        "delta": 1e-06,
        "adjacency": "row add/remove"
      }
    },
    {
      "condition_id": "A_california_housing",
      "dataset_id": "california_housing",
      "model": "EXP165 ResolutionAIM without COVERAGE/DEFER",
      "implementation_version": "frozen source manifest, no original source edits",
      "config_ref": "results/exp171_nocov_manual_vs_rag/A/protocol.json",
      "planned_parameters": {
        "execution_condition": "A",
        "levels": [
          32,
          16,
          8
        ],
        "late_level": 16,
        "max_model_size": 80,
        "max_iters": 1000,
        "shortlist": "manual37"
      },
      "planned_repetitions": 5,
      "planned_seed_policy": "Independent OS-entropy DP noise; public sampling/decoding1650000+rep; evaluation existing seed=rep",
      "planned_synthetic_rows": 16000,
      "planned_dp": {
        "epsilon": 1,
        "delta": 1e-06,
        "adjacency": "row add/remove"
      }
    },
    {
      "condition_id": "B_acs_mobility_ca",
      "dataset_id": "acs_mobility_ca",
      "model": "EXP165 ResolutionAIM without COVERAGE/DEFER",
      "implementation_version": "frozen source manifest, no original source edits",
      "config_ref": "results/exp171_nocov_manual_vs_rag/B/protocol.json",
      "planned_parameters": {
        "execution_condition": "B",
        "levels": [
          32,
          16,
          8
        ],
        "late_level": 16,
        "max_model_size": 80,
        "max_iters": 1000,
        "shortlist": "RAG47"
      },
      "planned_repetitions": 5,
      "planned_seed_policy": "Independent OS-entropy DP noise; public sampling/decoding1650000+rep; evaluation existing seed=rep",
      "planned_synthetic_rows": 64000,
      "planned_dp": {
        "epsilon": 1,
        "delta": 1e-06,
        "adjacency": "row add/remove"
      }
    },
    {
      "condition_id": "B_default_credit",
      "dataset_id": "default_credit",
      "model": "EXP165 ResolutionAIM without COVERAGE/DEFER",
      "implementation_version": "frozen source manifest, no original source edits",
      "config_ref": "results/exp171_nocov_manual_vs_rag/B/protocol.json",
      "planned_parameters": {
        "execution_condition": "B",
        "levels": [
          32,
          16,
          8
        ],
        "late_level": 16,
        "max_model_size": 80,
        "max_iters": 1000,
        "shortlist": "RAG47"
      },
      "planned_repetitions": 5,
      "planned_seed_policy": "Independent OS-entropy DP noise; public sampling/decoding1650000+rep; evaluation existing seed=rep",
      "planned_synthetic_rows": 24000,
      "planned_dp": {
        "epsilon": 1,
        "delta": 1e-06,
        "adjacency": "row add/remove"
      }
    },
    {
      "condition_id": "B_bank_marketing",
      "dataset_id": "bank_marketing",
      "model": "EXP165 ResolutionAIM without COVERAGE/DEFER",
      "implementation_version": "frozen source manifest, no original source edits",
      "config_ref": "results/exp171_nocov_manual_vs_rag/B/protocol.json",
      "planned_parameters": {
        "execution_condition": "B",
        "levels": [
          32,
          16,
          8
        ],
        "late_level": 16,
        "max_model_size": 80,
        "max_iters": 1000,
        "shortlist": "RAG47"
      },
      "planned_repetitions": 5,
      "planned_seed_policy": "Independent OS-entropy DP noise; public sampling/decoding1650000+rep; evaluation existing seed=rep",
      "planned_synthetic_rows": 36000,
      "planned_dp": {
        "epsilon": 1,
        "delta": 1e-06,
        "adjacency": "row add/remove"
      }
    },
    {
      "condition_id": "B_adult",
      "dataset_id": "adult",
      "model": "EXP165 ResolutionAIM without COVERAGE/DEFER",
      "implementation_version": "frozen source manifest, no original source edits",
      "config_ref": "results/exp171_nocov_manual_vs_rag/B/protocol.json",
      "planned_parameters": {
        "execution_condition": "B",
        "levels": [
          32,
          16,
          8
        ],
        "late_level": 16,
        "max_model_size": 80,
        "max_iters": 1000,
        "shortlist": "RAG47"
      },
      "planned_repetitions": 5,
      "planned_seed_policy": "Independent OS-entropy DP noise; public sampling/decoding1650000+rep; evaluation existing seed=rep",
      "planned_synthetic_rows": 40000,
      "planned_dp": {
        "epsilon": 1,
        "delta": 1e-06,
        "adjacency": "row add/remove"
      }
    },
    {
      "condition_id": "B_shoppers",
      "dataset_id": "shoppers",
      "model": "EXP165 ResolutionAIM without COVERAGE/DEFER",
      "implementation_version": "frozen source manifest, no original source edits",
      "config_ref": "results/exp171_nocov_manual_vs_rag/B/protocol.json",
      "planned_parameters": {
        "execution_condition": "B",
        "levels": [
          32,
          16,
          8
        ],
        "late_level": 16,
        "max_model_size": 80,
        "max_iters": 1000,
        "shortlist": "RAG47"
      },
      "planned_repetitions": 5,
      "planned_seed_policy": "Independent OS-entropy DP noise; public sampling/decoding1650000+rep; evaluation existing seed=rep",
      "planned_synthetic_rows": 10000,
      "planned_dp": {
        "epsilon": 1,
        "delta": 1e-06,
        "adjacency": "row add/remove"
      }
    },
    {
      "condition_id": "B_magic",
      "dataset_id": "magic",
      "model": "EXP165 ResolutionAIM without COVERAGE/DEFER",
      "implementation_version": "frozen source manifest, no original source edits",
      "config_ref": "results/exp171_nocov_manual_vs_rag/B/protocol.json",
      "planned_parameters": {
        "execution_condition": "B",
        "levels": [
          32,
          16,
          8
        ],
        "late_level": 16,
        "max_model_size": 80,
        "max_iters": 1000,
        "shortlist": "RAG47"
      },
      "planned_repetitions": 5,
      "planned_seed_policy": "Independent OS-entropy DP noise; public sampling/decoding1650000+rep; evaluation existing seed=rep",
      "planned_synthetic_rows": 15000,
      "planned_dp": {
        "epsilon": 1,
        "delta": 1e-06,
        "adjacency": "row add/remove"
      }
    },
    {
      "condition_id": "B_california_housing",
      "dataset_id": "california_housing",
      "model": "EXP165 ResolutionAIM without COVERAGE/DEFER",
      "implementation_version": "frozen source manifest, no original source edits",
      "config_ref": "results/exp171_nocov_manual_vs_rag/B/protocol.json",
      "planned_parameters": {
        "execution_condition": "B",
        "levels": [
          32,
          16,
          8
        ],
        "late_level": 16,
        "max_model_size": 80,
        "max_iters": 1000,
        "shortlist": "RAG47"
      },
      "planned_repetitions": 5,
      "planned_seed_policy": "Independent OS-entropy DP noise; public sampling/decoding1650000+rep; evaluation existing seed=rep",
      "planned_synthetic_rows": 16000,
      "planned_dp": {
        "epsilon": 1,
        "delta": 1e-06,
        "adjacency": "row add/remove"
      }
    }
  ],
  "baselines": [
    {
      "baseline_id": "REF_acs_mobility_ca",
      "experiment_id": "EXP-165",
      "condition_id": "PT_UNIF primary, PT_MID secondary",
      "dataset_id": "acs_mobility_ca",
      "selection_reason": "Original frozen EXP165 reference; same shared PrivTree parent releases",
      "source_ref": "results/exp165_privtree_resolution_selection/evaluation/acs_mobility_ca/{PT_UNIF,PT_MID}/rep{0..4}/flat_metrics.json"
    },
    {
      "baseline_id": "REF_default_credit",
      "experiment_id": "EXP-165",
      "condition_id": "PT_UNIF primary, PT_MID secondary",
      "dataset_id": "default_credit",
      "selection_reason": "Original frozen EXP165 reference; same shared PrivTree parent releases",
      "source_ref": "results/exp165_privtree_resolution_selection/evaluation/default_credit/{PT_UNIF,PT_MID}/rep{0..4}/flat_metrics.json"
    },
    {
      "baseline_id": "REF_bank_marketing",
      "experiment_id": "EXP-165",
      "condition_id": "PT_UNIF primary, PT_MID secondary",
      "dataset_id": "bank_marketing",
      "selection_reason": "Original frozen EXP165 reference; same shared PrivTree parent releases",
      "source_ref": "results/exp165_privtree_resolution_selection/evaluation/bank_marketing/{PT_UNIF,PT_MID}/rep{0..4}/flat_metrics.json"
    },
    {
      "baseline_id": "REF_adult",
      "experiment_id": "EXP-165",
      "condition_id": "PT_UNIF primary, PT_MID secondary",
      "dataset_id": "adult",
      "selection_reason": "Original frozen EXP165 reference; same shared PrivTree parent releases",
      "source_ref": "results/exp165_privtree_resolution_selection/evaluation/adult/{PT_UNIF,PT_MID}/rep{0..4}/flat_metrics.json"
    },
    {
      "baseline_id": "REF_shoppers",
      "experiment_id": "EXP-165",
      "condition_id": "PT_UNIF primary, PT_MID secondary",
      "dataset_id": "shoppers",
      "selection_reason": "Original frozen EXP165 reference; same shared PrivTree parent releases",
      "source_ref": "results/exp165_privtree_resolution_selection/evaluation/shoppers/{PT_UNIF,PT_MID}/rep{0..4}/flat_metrics.json"
    },
    {
      "baseline_id": "REF_magic",
      "experiment_id": "EXP-165",
      "condition_id": "PT_UNIF primary, PT_MID secondary",
      "dataset_id": "magic",
      "selection_reason": "Original frozen EXP165 reference; same shared PrivTree parent releases",
      "source_ref": "results/exp165_privtree_resolution_selection/evaluation/magic/{PT_UNIF,PT_MID}/rep{0..4}/flat_metrics.json"
    },
    {
      "baseline_id": "REF_california_housing",
      "experiment_id": "EXP-165",
      "condition_id": "PT_UNIF primary, PT_MID secondary",
      "dataset_id": "california_housing",
      "selection_reason": "Original frozen EXP165 reference; same shared PrivTree parent releases",
      "source_ref": "results/exp165_privtree_resolution_selection/evaluation/california_housing/{PT_UNIF,PT_MID}/rep{0..4}/flat_metrics.json"
    }
  ],
  "evaluation": {
    "protocol_id": "EXP139 path / EXP165 unchanged",
    "protocol_ref": "results/exp171_nocov_manual_vs_rag/protocol.json",
    "metric_definitions_ref": "results/exp171_nocov_manual_vs_rag/metadata/metric_definitions.json",
    "sampling_rules_ref": "scripts/exp149_evaluate.py",
    "baseline_comparisons": [
      {
        "condition_id": "A_acs_mobility_ca",
        "baseline_id": "REF_acs_mobility_ca",
        "compatibility": "unverified",
        "reason": "Input/source hashes checked. Final public/evaluation parity records are linked; no premature final pass claim.",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/tests/evaluation_parity.json"
      },
      {
        "condition_id": "A_default_credit",
        "baseline_id": "REF_default_credit",
        "compatibility": "unverified",
        "reason": "Input/source hashes checked. Final public/evaluation parity records are linked; no premature final pass claim.",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/tests/evaluation_parity.json"
      },
      {
        "condition_id": "A_bank_marketing",
        "baseline_id": "REF_bank_marketing",
        "compatibility": "unverified",
        "reason": "Input/source hashes checked. Final public/evaluation parity records are linked; no premature final pass claim.",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/tests/evaluation_parity.json"
      },
      {
        "condition_id": "A_adult",
        "baseline_id": "REF_adult",
        "compatibility": "unverified",
        "reason": "Input/source hashes checked. Final public/evaluation parity records are linked; no premature final pass claim.",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/tests/evaluation_parity.json"
      },
      {
        "condition_id": "A_shoppers",
        "baseline_id": "REF_shoppers",
        "compatibility": "unverified",
        "reason": "Input/source hashes checked. Final public/evaluation parity records are linked; no premature final pass claim.",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/tests/evaluation_parity.json"
      },
      {
        "condition_id": "A_magic",
        "baseline_id": "REF_magic",
        "compatibility": "unverified",
        "reason": "Input/source hashes checked. Final public/evaluation parity records are linked; no premature final pass claim.",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/tests/evaluation_parity.json"
      },
      {
        "condition_id": "A_california_housing",
        "baseline_id": "REF_california_housing",
        "compatibility": "unverified",
        "reason": "Input/source hashes checked. Final public/evaluation parity records are linked; no premature final pass claim.",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/tests/evaluation_parity.json"
      },
      {
        "condition_id": "B_acs_mobility_ca",
        "baseline_id": "REF_acs_mobility_ca",
        "compatibility": "unverified",
        "reason": "Input/source hashes checked. Final public/evaluation parity records are linked; no premature final pass claim.",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/tests/evaluation_parity.json"
      },
      {
        "condition_id": "B_default_credit",
        "baseline_id": "REF_default_credit",
        "compatibility": "unverified",
        "reason": "Input/source hashes checked. Final public/evaluation parity records are linked; no premature final pass claim.",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/tests/evaluation_parity.json"
      },
      {
        "condition_id": "B_bank_marketing",
        "baseline_id": "REF_bank_marketing",
        "compatibility": "unverified",
        "reason": "Input/source hashes checked. Final public/evaluation parity records are linked; no premature final pass claim.",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/tests/evaluation_parity.json"
      },
      {
        "condition_id": "B_adult",
        "baseline_id": "REF_adult",
        "compatibility": "unverified",
        "reason": "Input/source hashes checked. Final public/evaluation parity records are linked; no premature final pass claim.",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/tests/evaluation_parity.json"
      },
      {
        "condition_id": "B_shoppers",
        "baseline_id": "REF_shoppers",
        "compatibility": "unverified",
        "reason": "Input/source hashes checked. Final public/evaluation parity records are linked; no premature final pass claim.",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/tests/evaluation_parity.json"
      },
      {
        "condition_id": "B_magic",
        "baseline_id": "REF_magic",
        "compatibility": "unverified",
        "reason": "Input/source hashes checked. Final public/evaluation parity records are linked; no premature final pass claim.",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/tests/evaluation_parity.json"
      },
      {
        "condition_id": "B_california_housing",
        "baseline_id": "REF_california_housing",
        "compatibility": "unverified",
        "reason": "Input/source hashes checked. Final public/evaluation parity records are linked; no premature final pass claim.",
        "evidence_ref": "results/exp171_nocov_manual_vs_rag/tests/evaluation_parity.json"
      }
    ]
  },
  "versions": {
    "execution_code_commit": null,
    "frozen_source_manifest_ref": "results/exp171_nocov_manual_vs_rag/freeze_record.json"
  },
  "artifacts": {
    "results_root": "results/exp171_nocov_manual_vs_rag",
    "run_manifest_ref": "results/exp171_nocov_manual_vs_rag/supervisor_status.json",
    "run_metadata_pattern": "results/exp171_nocov_manual_vs_rag/{A,B}/runs/{dataset}/{decoder}/rep{0..4}/run_metadata.json",
    "evaluation_results_pattern": "results/exp171_nocov_manual_vs_rag/{A,B}/evaluation/{dataset}/{decoder}/rep{0..4}/flat_metrics.json",
    "completion_ref": "results/exp171_nocov_manual_vs_rag/supervisor_status.json",
    "execution_logs_pattern": "results/exp171_nocov_manual_vs_rag/logs/*.log"
  }
}
---

# EXP-171 · EXP165 COVERAGE·DEFER 제거 후 수동 관계와 LLM+RAG 관계 비교

|항목|내용|
|---|---|
|기간|2026-11-19 ~ 2026-11-20 KST|
|상태|✅ 완료 (2026-11-20 13:29 KST, A·B·C 생성·평가·집계 완료)|
|데이터셋|기존 7개 분할 그대로|
|생성 모델|EXP165 적응적 해상도 AIM, COVERAGE=0·DEFER=false|
|평가 모델|기존 XGBoost·RF TSTR 평가기|
|평가 축|Utility·Fidelity·Privacy|
|한 줄 결론|COVERAGE·DEFER 제거는 손해 없음(A−REF 1:0:20). 수동→RAG 교체는 대체로 비슷(B−A 2:1:18), Shoppers XGB만 하락. 21칸 재집계, 사전 성공 기준 없음|

## 1. 왜 했나

A는 EXP165에서 COVERAGE와 DEFER만 제거하고 기존 수동37쌍을 유지한다. B는 A의 수동 목록을 EXP169 v2 RAG47쌍으로 교체한다. 합집합61쌍 실험이 아니다. REF=기존 EXP165. 이전 EXP167은 EXP164의 고정16 해상도 제거 실험이므로 이번 적응적32/16/8과 다르다.

## 2. 설정 한눈에 보기

### 2.1 데이터셋·분할

|데이터셋|계획 합성 행 수|기존 평가 공통N|A 수동 후보|B RAG 후보|
|---|---:|---:|---:|---:|
|acs_mobility_ca|64000|2000|8|12|
|default_credit|24000|2400|11|12|
|bank_marketing|36000|2000|4|5|
|adult|40000|2000|2|0|
|shoppers|10000|2000|4|5|
|magic|15000|2000|5|8|
|california_housing|16000|2000|3|5|

Train/Holdout/Test·열 역할·목표 열·클리핑·기존 전처리는 EXP139 binding과 EXP165 protocol의 입력 경로를 재사용한다. 원자료 행 수·분할 비율·fraud 비율을 새로 추정해 기입하지 않는다. Housing은 회귀이며 fraud 분류 표를 적용하지 않는다.

### 2.2 Feature schema

데이터셋별 schema.json·inverse.json·domain.json·workload.json 경로는 EXP139 bindings와 EXP165 inputs를 따른다. 관계 후보는 workload의 정확한 열 순서로 표현하고 집합·우선순위는 그대로 보존한다. target 관계 추가 없음.

### 2.3 모델

PrivTree35개 DP 경계는 EXP165에서 공유. AIM은 A/B 각각 독립 실행한다. 적응적32/16/8·LATE16·모델 한도80MiB·max_iters1000·고정 workload를 보존한다. AIM 공유 checkpoint는 검증되지 않아 사용하지 않는다. 비밀 DP 난수는 OS entropy로 독립 생성하며 seed/state를 저장하지 않는다. 공개 샘플링/복원 seed1650000+rep. 7×5×2=70회 새 생성, UNIF/MID140개 후처리 출력·평가.

전체ρ 배분은 PrivTree10%, AIM본학습85.5%, LATE예약4.5%. 각 조건 ε≤1,δ=10⁻⁶,row add/remove. 전체 공동 공개·이전 공개·반복 표본은 합성 회계가 필요하며 공동 ε=1 주장이 아니다. 이미 측정한 후보는 LATE에서 제외하고, 모델 크기 제한을 초과하는 후보는 원래 규칙대로 제외한다. 후보 수와 실제 측정 수는 다를 수 있다.

CPU48–63,4작업자×4코어,GPU미사용. Housing rep0 A/B는 5회 중 첫 반복으로 포함하고 둘 다 검증 통과한 뒤 나머지를 실행한다. 생성 실패시 새 비공개 질의를 중단하고 실행 중 작업은 강제 종료하지 않는다. 비공개 자동 재질의·최고값 재추첨 없음.

### 2.4 평가지표

기존 EXP139/EXP165 평가 경로를 그대로 사용한다. 주 복원 UNIF, 보조 MID. Utility 분류 XGB 공통N PR-AUC↑, Housing RMSE↓. Fidelity WD3↓·Spearman오차↓ 주 비교, WD1/WD2 보조. Privacy 공통N MIA maxAUC→0.5·TPR@1%FPR↓와 전체N 평가를 구분한다. 경험적 공격 결과는 형식적 DP 보장과 다르다. 세부 키·방향·집계는 metadata/metric_definitions.json.

## 3. 한 일 (타임라인)

- 사용자 승인: “ㄴㅓ말대로 실험A,B 진행해줘”. 원본 동결 소스와 기존 결과표는 수정하지 않음.
- 다른 세션 EXP170과 충돌을 피해서 EXP171 등록. CPU 코어도 분리.
- 최초 공개 검증에서 새 어댑터의 사전순 열 정렬 오류를 발견. 비공개 학습 전, workload 열 순서로만 수정. 47개 관계 집합·순위 불변. 최초 실패 로그·구 프로토콜은 tests/에 보존.
- 수정 후 전체14조건과 회계·평가기·집계 테스트를 다시 통과해야 동결·비공개 실행 허용.
- 실제 시작/종료/검증 결과는 tests/ 및 supervisor_status.json·logs/를 원본으로 확인.

## 4. 결과

### 4.1 21칸 요약 (2026-11-21 정리)

저장된 비교 파일 `results/exp171_nocov_manual_vs_rag/runtime_abc_v3/summary/` (`contrasts.csv`, `mean_sd.csv`, `report.md`)의 PT_UNIF 주 지표(XGB 공통 N PR-AUC·Housing RMSE·wsd3·Spearman 오차, 95% bootstrap 구간)를 EXP-149 이름표 규칙으로 다시 센 것이다. 이 실험은 성공 기준을 사전에 두지 않았으므로 판정이 아니라 요약이다. REF = EXP-165 PTRES, C = EXP-172.

| 비교 | 뜻 | 좋음 / 나쁨 / 구분 안 됨 | 이름표 | 갈린 칸 |
|---|---|---|---|---|
| A−REF | COVERAGE·DEFER 제거 | 1 / 0 / 20 | R1 | 좋음: ACS XGB |
| B−A | 수동 37쌍 → RAG 47쌍 | 2 / 1 / 18 | R1 | 좋음: Bank XGB·wsd3 / 나쁨: Shoppers XGB (−0.040) |
| B−REF | 최종 모델 전체 차이 | 2 / 3 / 16 | R2 | 좋음: ACS XGB, Bank wsd3 / 나쁨: Adult wsd3, Shoppers XGB·Spearman |
| C−A (EXP-172) | LATE 제거(예약 예산은 AIM으로) | 1 / 0 / 20 | R1 | 좋음: Default XGB |
| C−B (EXP-172) | RAG LATE 제거 | 3 / 3 / 15 | R2 | 좋음: Adult·Shoppers XGB, Shoppers Spearman / 나쁨: ACS Spearman, Bank wsd3, Shoppers wsd3 (+0.112) |
| C−REF (EXP-172) | 세 장치 모두 제거 | 3 / 3 / 15 | R2 | 좋음: ACS XGB·wsd3, MAGIC XGB / 나쁨: Bank·Adult wsd3, Shoppers wsd3 (+0.190) |

### 4.2 5회 평균 (PT_UNIF)

| 데이터셋 | XGB REF / A / B / C | wsd3 REF / A / B / C | Spearman REF / A / B / C |
|---|---|---|---|
| ACS | 0.869 / 0.871 / 0.871 / 0.872 | 0.034 / 0.036 / 0.034 / 0.033 | 0.030 / 0.035 / 0.033 / 0.041 |
| Adult | 0.757 / 0.751 / 0.754 / 0.758 | 0.038 / 0.041 / 0.040 / 0.041 | 0.039 / 0.040 / 0.040 / 0.039 |
| Bank | 0.343 / 0.338 / 0.349 / 0.350 | 0.041 / 0.049 / 0.037 / 0.046 | 0.039 / 0.039 / 0.039 / 0.039 |
| Housing (RMSE) | 0.679 / 0.673 / 0.676 / 0.677 | 2.20 / 2.63 / 2.65 / 1.78 | 0.047 / 0.048 / 0.043 / 0.047 |
| Default | 0.491 / 0.494 / 0.497 / 0.502 | 0.058 / 0.060 / 0.061 / 0.058 | 0.064 / 0.062 / 0.065 / 0.068 |
| MAGIC | 0.911 / 0.913 / 0.912 / 0.914 | 0.057 / 0.054 / 0.054 / 0.054 | 0.037 / 0.037 / 0.037 / 0.035 |
| Shoppers | 0.634 / 0.631 / 0.591 / 0.627 | 0.165 / 0.231 / 0.242 / 0.355 | 0.086 / 0.088 / 0.090 / 0.086 |

출처: `runtime_abc_v3/summary/mean_sd.csv`. 결과표 반영(B)은 아래 2026-11-20 14:34 절.

### 4.3 관찰 · 해석 (2026-11-21)

- **관찰:** 21칸 대부분이 구분되지 않는다. 눈에 띄는 차이는 Shoppers에 몰려 있다(B의 XGB 하락, A·B·C 모두 REF보다 wsd3 큼).
- **해석:** COVERAGE·DEFER는 빼도 성능 손실이 확인되지 않았다(EXP-167과 같은 방향). RAG 47쌍은 수동 37쌍을 대체할 만큼 비슷하나, Shoppers 예측 하락의 원인은 확인하지 않았다(후보 쌍이 달라서인지 잡음인지 미분리). LATE를 뺀 C는 Shoppers wsd3가 크게 나빠져 LATE의 역할은 데이터셋 의존적이다.

(아래는 실행 전 작성한 원문)

아직 결과 없음. 실행·평가 성공 확인 후 summary/per_run.csv,mean_sd.csv,contrasts.csv,mechanism.csv,report.md에 전체 반복·평균/표본SD·차이 구간 기록. 성능이 유리한 반복만 선택하지 않는다. 대표 결과표 자동 반영 없음.

## 5. 관찰 · 해석

A−REF는 COVERAGE·DEFER 결합 제거, B−A는 자동 후보 목록 대체, B−REF는 전체 최종 모델 차이. 같은 PrivTree 반복 블록을 함께 bootstrap10000회 재추출한다. 비밀 AIM 난수는 독립이다. 데이터셋당5블록의 탐색적 구간이고 다중비교 보정 없음. 후보 개수·순서·노이즈 배분까지 포함한 선택 방식의 효과이며 LLM 의미 추론·검색 자체의 효과로 단정하지 않는다.

## 6. 한계 · 이슈

47쌍은 인용·형식 검증을 통과한 실험 후보이며 중요성·의미 검증 완료 목록이 아니다. ACS ESR/WKHP 시간창과 현재 AGEP19–34 밖의 나이 설명, Housing MedInc–HouseAge 및 MAGIC 일부 기하 설명의 약한 근거를 기록한다. 강제 제약으로 쓰지 않고 DP 질의 후보로만 사용하며 결과에 따른 임의 가지치기 없음. Adult RAG 후보0개는 그대로 유지. 기존 7개 개발 데이터셋으로 새 데이터 일반화/SOTA를 주장하지 않는다.

## 7. 다음 단계

- 공개 검증 전체 재통과 → 소스·입력·부모 DP 경계·프로토콜 동결.
- 본 반복에 포함되는 Housing A/B 점검 → 나머지68회 → UNIF/MID 평가140회 → 전체 집계.
- 사용자에게 결과·손익·실제 LATE 측정 수·노이즈·합성 회계를 먼저 제시.

## 8. 재현 정보

프로토콜: results/exp171_nocov_manual_vs_rag/protocol.json 및 A/B/protocol.json. 동결 버전은 freeze_record.json의 SHA256를 기준으로 하며 현재 Git HEAD를 과거 실행 버전으로 대체하지 않는다. 각 run_metadata에 실제 설정·PID·시각·행수·합성CSV hash,accounting에 개별 DP 비용,ablation_check에 제거 상태·실제 후보 선별 검증을 저장한다. 반복 seed와 평가 설정은 기존 경로 그대로 유지한다. 진행은 김영석/진행현황/EXP171_COVERAGE_DEFER제거_수동_vs_RAG.md에서 자동 갱신한다.

예상 생성14–26시간+평가6–10시간(4작업자,EXP165 생성28.41·UNIF6.55·MID5.78 worker-hours/조건 실측 기반). 공유 서버 부하·선택 경로 조건부. 본 실행 시작시 완료 예상 KST 자동 기록.

공개 재검증 범위 2026-11-19T20:36:06+09:00: 최종 프로토콜 hash로 생성14조건은 모두 재검증. 관계 열 방향 수정과 무관한 독립 메커니즘·고정 REF 출력 평가기 재현성·집계 검사는 최초 통과 기록을 재사용하며 불필요한 재평가는 하지 않는다. 최종 public_generation.json에 재사용 검증 목록 명시.

검증·동결·승인 기록: 2026-11-19T20:49:19+09:00. 공개 테스트 5개 묶음 통과. 비공개 질의 시작 전 동결.

실제 CPU 실행 시작: 2026-11-19T20:49:19+09:00. 진행 자동 갱신 활성.

실행 병렬도 개정 요청: 2026-11-19T20:56:12+09:00. 원 설계·동결은 보존. experiments/2026-11-19_EXP171_CPU_병렬실행_개정.md 및 runtime_parallel_v2/ 참조.

실행 종료: 2026-11-19T21:11:40+09:00, 실패 기록 있음; 자동 재시도 없음.

CPU 실행 개정 시작: 2026-11-19T21:18:39+09:00. runtime_parallel_v2/ 실행 개정·검증 기록 참조. 기존 학습 강제 종료·비공개 재생성 없음.

실행 종료: 2026-11-20T13:29:23+09:00, 생성·평가·집계 완료.

## 2026-11-20 14:34 KST · 사용자 승인에 따른 B 최종 비교표 반영

사용자 요청: “7개데이터셋 통합비교최종 md파일에 B실험 결과 추가해줘”. `결과표(new)/7개데이터셋_통합비교_최종.md`에 B/PT_UNIF 5회 결과 58개 지표 셀을 추가했다. 공개본 MIA·공통 N utility·기존 WD/Spearman 정의와 표본 표준편차를 유지했다. 기존 580개 수치 셀은 보존하고 전체 11개 모델의 표시 평균으로 색상만 다시 계산했다. 생성35개 DP 회계와 평가35개 완료 검사 통과, 통합 집계57개 지표 교차 확인(통합 CSV에 없는 RF R²는 원본 metrics.json에서 집계). 새 실행·평가·DP 질의 없음. 전후 사본·추가 값·출처 해시는 `results/exp171_nocov_manual_vs_rag/table_update_final_B/`에 보관했다. 다른 결과표는 수정하지 않았다.
