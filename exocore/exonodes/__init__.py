"""ExoCore 704-ExoNode / 86-Bank Cognitive Mesh & Cross-Socket Transfer Package.

Provides:
  - Canonical 704-ExoNode / 86-Bank registry (`exocore.exonodes.banks`)
  - Unified single-matmul 704-ExoNode Mesh (`ExoCore704NodeMesh`, `ExoNodeFusedTrunk704`,
    `ExoNodeStructuralUpgradeLayer704`, `get_default_exonode_mesh_704`, `certify_mesh_704`)
  - Kronecker + Butterfly + Clifford Cl(3,1) + Tensor-Train MPS primitives
    (`exocore.exonodes.kronecker_clifford_trunk`)
  - Structural self-upgrade geometry: `HierarchicalBankCentroidRouter`, Löwdin Stiefel
    `St(128, 86)` decoherence, Parseval tight-frame whitening, and `OnlineConformalNodeCalibrator`
    (`exocore.exonodes.structural_upgrade_engine`)
  - Cross-dimensional Neural Bus socket transfer adapters (`cascade_socket_adapter`,
    `neural_socket_transfer_lab`)
"""
from __future__ import annotations

from exocore.exonodes.banks import (
    BANK_METADATA_86,
    BANK_MODULE_NAMES,
    BANK_RANGES_86,
    EXPECTED_BANK_COUNT,
    EXPECTED_EXONODE_COUNT,
    EXONODE_ID_TO_BANK,
    EXONODE_ID_TO_NAME,
    EXONODE_IDS,
    EXONODE_NAME_TO_ID,
    EXONODE_NAMES_704_CANONICAL,
    exonode_id_to_bank_index,
    get_bank_metadata,
    list_banks,
    load_bank_module,
)
from exocore.exonodes.kronecker_clifford_trunk import (
    ButterflyOrthogonalMixer,
    CliffordRotorLayer,
    KroneckerOperator,
    TensorTrainMicroCore,
)
from exocore.exonodes.mesh_704 import (
    ExoCore704NodeMesh,
    ExoNodeFusedTrunk704,
    ExoNodeStructuralUpgradeLayer704,
    certify_mesh_704,
    detect_domain_exonode_triggers_704,
    get_default_exonode_mesh_704,
    is_casual_chat_exonode_prompt,
)
from exocore.exonodes.structural_upgrade_engine import (
    HierarchicalBankCentroidRouter,
    OnlineConformalNodeCalibrator,
    lowdin_symmetric_orthogonalize,
    parseval_tight_frame_whiten,
)

__all__ = [
    "EXPECTED_EXONODE_COUNT",
    "EXPECTED_BANK_COUNT",
    "EXONODE_IDS",
    "EXONODE_NAMES_704_CANONICAL",
    "EXONODE_NAME_TO_ID",
    "EXONODE_ID_TO_NAME",
    "EXONODE_ID_TO_BANK",
    "BANK_METADATA_86",
    "BANK_RANGES_86",
    "BANK_MODULE_NAMES",
    "exonode_id_to_bank_index",
    "get_bank_metadata",
    "list_banks",
    "load_bank_module",
    "KroneckerOperator",
    "ButterflyOrthogonalMixer",
    "CliffordRotorLayer",
    "TensorTrainMicroCore",
    "HierarchicalBankCentroidRouter",
    "OnlineConformalNodeCalibrator",
    "lowdin_symmetric_orthogonalize",
    "parseval_tight_frame_whiten",
    "ExoNodeFusedTrunk704",
    "ExoNodeStructuralUpgradeLayer704",
    "ExoCore704NodeMesh",
    "get_default_exonode_mesh_704",
    "detect_domain_exonode_triggers_704",
    "is_casual_chat_exonode_prompt",
    "certify_mesh_704",
]
