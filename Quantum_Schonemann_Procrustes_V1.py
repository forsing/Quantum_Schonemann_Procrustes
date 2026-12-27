# Quantum_Schonemann_Procrustes 



# =============================================================================
# Quantum_Schonemann_Procrustes_V1.py
# =============================================================================
#
# Quantum Schonemann Procrustes V1
#
# Peter H. Schonemann
# Orthogonal Procrustes Problem
# Complex Unitary Procrustes Alignment
# Temporal Quantum Representation
# Graph Quantum Representation
# Dual Conditional Unitary Operators
# Coherent Quantum Alignment
# Exact 21-Edge Joint Distribution
# Exact Global MAP
#
# Python 3.11
# Qiskit 1.4.4
# Apple Silicon M1 Pro | 16 GB RAM
#
# =============================================================================


import math
import random
import re

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator, Statevector


random.seed(39)
np.random.seed(39)


# =============================================================================
# CSV
# =============================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# =============================================================================
# CONFIGURATION
# =============================================================================

N_NUMBERS = 39
DRAW_SIZE = 7

REPRESENTATION_DIM = 8

DATA_QUBITS = 3
VIEW_QUBITS = 1
CONDITION_QUBITS = 1

TOTAL_QUBITS = 5

HILBERT_DIM = 2 ** TOTAL_QUBITS

PAIR_COUNT = math.comb(
    N_NUMBERS,
    2,
)

DRAW_PAIR_COUNT = math.comb(
    DRAW_SIZE,
    2,
)

MAX_CONSECUTIVE = 4

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

MIN_HISTORY = 150

BATCH_SIZE = 64

DETAILS = False

EPS = 1.0e-13

NUMBER_INDICES = np.arange(
    N_NUMBERS,
    dtype=np.int64,
)

PAIR_I, PAIR_J = np.triu_indices(
    N_NUMBERS,
    k=1,
)

EXPECTED_COMBINATIONS = math.comb(
    N_NUMBERS,
    DRAW_SIZE,
)


# =============================================================================
# MODEL PARAMETERS
# =============================================================================

TIME_CONSTANTS = np.array(
    [
        2.0,
        3.0,
        5.0,
        8.0,
        13.0,
        21.0,
        34.0,
        55.0,
    ],
    dtype=np.float64,
)

GRAPH_DECAYS = (
    0.970,
    0.990,
    0.997,
)

PHASE_STRENGTHS = (
    0.75,
    1.50,
    2.50,
)

ALIGNMENT_STRENGTHS = (
    -2.00,
    -1.00,
    -0.50,
    -0.25,
    -0.10,
    0.10,
    0.25,
    0.50,
    1.00,
    2.00,
)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass(frozen=True)
class Parameters:

    graph_decay: float
    phase_strength: float
    alignment_strength: float


@dataclass
class Representations:

    temporal: np.ndarray
    graph: np.ndarray


@dataclass
class ProcrustesModel:

    together: np.ndarray
    separated: np.ndarray
    singular_together: np.ndarray
    singular_separated: np.ndarray
    circuit: QuantumCircuit
    operator: np.ndarray
    alignment_block: np.ndarray
    transitions: int


@dataclass
class Result:

    filename: str
    validation_nll: float
    test_nll: float
    next_numbers: tuple
    parameters: Parameters
    next_scores: np.ndarray
    next_pair_masses: np.ndarray
    together_operator: np.ndarray
    separated_operator: np.ndarray
    next_log_probability: float
    unconstrained_next: tuple
    history: np.ndarray


# =============================================================================
# NUMERICAL SAFETY
# =============================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def check_finite(array, name):

    require(
        np.all(np.isfinite(array)),
        f"{name}: neispravne numericke vrednosti.",
    )


def check_unitary(matrix, name):

    require(
        matrix.ndim == 2
        and matrix.shape[0] == matrix.shape[1],
        f"{name}: operator nije kvadratan.",
    )

    identity = np.eye(
        matrix.shape[0],
        dtype=np.complex128,
    )

    error = float(
        np.max(
            np.abs(
                matrix.conj().T @ matrix
                - identity
            )
        )
    )

    require(
        np.isfinite(error)
        and error < 1.0e-9,
        f"{name}: greska unitarnosti {error}",
    )


# =============================================================================
# CSV READER
# =============================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            fields = [
                field
                for field in re.split(
                    r"[,;\s]+",
                    line,
                )
                if field
            ]

            if len(fields) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"pronadjeno {len(fields)} brojeva."
                )

            try:

                numbers = tuple(
                    int(field)
                    for field in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan numericki podatak."
                ) from error

            if len(set(numbers)) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljeni brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N_NUMBERS:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "brojevi moraju biti od 1 do 39."
                )

            rows.append(
                tuple(sorted(numbers))
            )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    require(
        len(draws) >= MIN_HISTORY,
        f"{path.name}: nedovoljna istorija.",
    )

    require(
        draws.shape == (len(draws), DRAW_SIZE),
        f"{path.name}: neispravan oblik podataka.",
    )

    return draws


def encode_draws(draws):

    occupation = np.zeros(
        (len(draws), N_NUMBERS),
        dtype=np.float64,
    )

    occupation[
        np.arange(len(draws))[:, None],
        draws - 1,
    ] = 1.0

    require(
        np.all(
            occupation.sum(axis=1) == DRAW_SIZE
        ),
        "Neispravno kodiranje kombinacija.",
    )

    return occupation


# =============================================================================
# REPRESENTATION A
# TEMPORAL GEOMETRY
# =============================================================================
#
# Za svaki broj konstruiše se osam vremenskih koordinata.
#
# Svaka koordinata ima sopstvenu vremensku konstantu.
#
# m_k(t) = decay_k*m_k(t-1) + X(t)
#
# Normalizacija se vrši samo prema do tada raspoloživoj
# istoriji.
#
# =============================================================================

def build_temporal_features(occupation):

    n = len(occupation)

    dimension = REPRESENTATION_DIM

    decay = np.exp(
        -1.0 / TIME_CONSTANTS
    )

    memory = np.zeros(
        (
            N_NUMBERS,
            dimension,
        ),
        dtype=np.float64,
    )

    normalization = np.zeros(
        dimension,
        dtype=np.float64,
    )

    features = np.empty(
        (
            n,
            N_NUMBERS,
            dimension,
        ),
        dtype=np.float64,
    )

    for t in range(n):

        memory = (
            memory * decay[None, :]
            + occupation[t, :, None]
        )

        normalization = (
            normalization * decay
            + 1.0
        )

        features[t] = (
            memory
            / normalization[None, :]
        )

    check_finite(
        features,
        "Temporal representation",
    )

    return features


# =============================================================================
# REPRESENTATION B
# DYNAMIC CO-OCCURRENCE GRAPH
# =============================================================================
#
# Čvorovi predstavljaju brojeve 1..39.
#
# Svako istorijsko kolo dodaje 21 neusmerenu vezu.
#
# G_t = decay*G_(t-1) + X_t X_t^T
#
# Dijagonalni elementi se uklanjaju.
#
# Za svaki čvor posmatra se:
#
# 1. Istorijska struktura njegovih veza.
# 2. Aktivnost susednih čvorova na osam skala.
# 3. Odstupanje susedstva od trenutne globalne aktivnosti.
#
# =============================================================================

def build_graph_features(
    occupation,
    temporal_features,
    graph_decay,
):

    require(
        0.0 < graph_decay < 1.0,
        "Neispravno opadanje grafovske memorije.",
    )

    n = len(occupation)

    adjacency = np.zeros(
        (
            N_NUMBERS,
            N_NUMBERS,
        ),
        dtype=np.float64,
    )

    graph_features = np.empty_like(
        temporal_features
    )

    for t in range(n):

        adjacency *= graph_decay

        selected = np.flatnonzero(
            occupation[t]
        )

        adjacency[
            np.ix_(
                selected,
                selected,
            )
        ] += 1.0

        np.fill_diagonal(
            adjacency,
            0.0,
        )

        degree = adjacency.sum(
            axis=1,
            keepdims=True,
        )

        activity = temporal_features[t]

        weighted_neighbors = (
            adjacency @ activity
        )

        global_activity = activity.mean(
            axis=0,
            keepdims=True,
        )

        neighbors = np.divide(
            weighted_neighbors,
            degree,
            out=np.broadcast_to(
                global_activity,
                weighted_neighbors.shape,
            ).copy(),
            where=degree > EPS,
        )

        # Drugi red grafovskih veza.

        second_neighbors = np.divide(
            adjacency @ neighbors,
            degree,
            out=neighbors.copy(),
            where=degree > EPS,
        )

        graph_features[t] = (
            neighbors
            - global_activity
            + 0.50
            * (
                neighbors
                - second_neighbors
            )
        )

    check_finite(
        graph_features,
        "Graph representation",
    )

    return graph_features


# =============================================================================
# QUANTUM REPRESENTATION ENCODING
# =============================================================================
#
# Svaki kandidat dobija dve kompleksne reprezentacije:
#
# |A_i> = vremenska reprezentacija
# |B_i> = grafovska reprezentacija
#
# Modul nosi veličinu koordinata.
# Relativne faze čuvaju njihov smer i međusobne razlike.
#
# =============================================================================

def normalize_complex_states(states):

    norms = np.sqrt(
        np.sum(
            np.abs(states) ** 2,
            axis=-1,
            keepdims=True,
        )
    )

    require(
        np.all(norms > EPS),
        "Nulta norma kvantne reprezentacije.",
    )

    normalized = states / norms

    check_finite(
        normalized,
        "Normalized quantum representations",
    )

    require(
        np.allclose(
            np.sum(
                np.abs(normalized) ** 2,
                axis=-1,
            ),
            1.0,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Kvantna reprezentacija nije normalizovana.",
    )

    return normalized


def encode_temporal_representation(
    temporal_features,
    phase_strength,
):

    centered = (
        temporal_features
        - temporal_features.mean(
            axis=1,
            keepdims=True,
        )
    )

    scale = np.sqrt(
        np.mean(
            centered * centered,
            axis=1,
            keepdims=True,
        )
    )

    normalized = np.divide(
        centered,
        scale,
        out=np.zeros_like(centered),
        where=scale > EPS,
    )

    phase = (
        phase_strength
        * np.arctan(normalized)
    )

    magnitude = np.sqrt(
        1.0 + normalized ** 2
    )

    states = (
        magnitude
        * np.exp(
            1j * phase
        )
    )

    return normalize_complex_states(
        states
    )


def encode_graph_representation(
    graph_features,
    phase_strength,
):

    centered = (
        graph_features
        - graph_features.mean(
            axis=1,
            keepdims=True,
        )
    )

    scale = np.sqrt(
        np.mean(
            centered * centered,
            axis=1,
            keepdims=True,
        )
    )

    normalized = np.divide(
        centered,
        scale,
        out=np.zeros_like(centered),
        where=scale > EPS,
    )

    displacement = np.zeros_like(
        normalized
    )

    displacement[
        :,
        :,
        1:,
    ] = (
        normalized[:, :, 1:]
        - normalized[:, :, :-1]
    )

    phase = (
        phase_strength
        * (
            np.arctan(normalized)
            + 0.50
            * np.arctan(displacement)
        )
    )

    magnitude = np.sqrt(
        1.0
        + normalized ** 2
        + 0.25 * displacement ** 2
    )

    states = (
        magnitude
        * np.exp(
            1j * phase
        )
    )

    return normalize_complex_states(
        states
    )


def build_representations(
    temporal_features,
    graph_features,
    phase_strength,
):

    temporal = encode_temporal_representation(
        temporal_features,
        phase_strength,
    )

    graph = encode_graph_representation(
        graph_features,
        phase_strength,
    )

    return Representations(
        temporal=temporal,
        graph=graph,
    )


# =============================================================================
# SCHONEMANN COMPLEX UNITARY PROCRUSTES
# =============================================================================
#
# Za dva kompleksna vektora a i b traži se:
#
# U* = argmin_U sum ||U a - b||^2
#
# uz uslov:
#
# U†U = I
#
# Cross operator:
#
# C = sum b a†
#
# SVD:
#
# C = L S R†
#
# Optimalni unitarni operator:
#
# U = L R†
#
# =============================================================================

def procrustes_unitary(cross_operator):

    check_finite(
        cross_operator,
        "Procrustes cross operator",
    )

    require(
        cross_operator.shape == (
            REPRESENTATION_DIM,
            REPRESENTATION_DIM,
        ),
        "Neispravna dimenzija Procrustes operatora.",
    )

    left, singular_values, right_h = np.linalg.svd(
        cross_operator,
        full_matrices=False,
    )

    unitary = (
        left @ right_h
    )

    check_unitary(
        unitary,
        "Schonemann unitary",
    )

    check_finite(
        singular_values,
        "Procrustes singular values",
    )

    # Provera optimalne vrednosti:
    #
    # max Re Tr(U† C) = sum singular_values

    objective = float(
        np.trace(
            unitary.conj().T
            @ cross_operator
        ).real
    )

    optimum = float(
        singular_values.sum()
    )

    require(
        math.isclose(
            objective,
            optimum,
            rel_tol=1.0e-8,
            abs_tol=1.0e-8,
        ),
        "Procrustes operator nije dostigao SVD optimum.",
    )

    return (
        unitary,
        singular_values,
    )


# =============================================================================
# CONDITIONAL PAIR ALIGNMENT
# =============================================================================
#
# Za par kandidata (i,j):
#
# delta_A = A_i - A_j
# delta_B = B_i - B_j
#
# Uče se dva različita operatora:
#
# U_together:
# oba broja su izvučena u narednom kolu.
#
# U_separated:
# tačno jedan broj je izvučen u narednom kolu.
#
# Svaki istorijski prelaz koristi isključivo
# reprezentacije formirane PRE ciljnog kola.
#
# =============================================================================

def accumulate_cross_operators(
    representations,
    occupation,
    history_end,
):

    require(
        2 <= history_end <= len(occupation),
        "Neispravna granica Procrustes ucenja.",
    )

    together = np.zeros(
        (
            REPRESENTATION_DIM,
            REPRESENTATION_DIM,
        ),
        dtype=np.complex128,
    )

    separated = np.zeros_like(
        together
    )

    together_count = 0
    separated_count = 0

    for t in range(
        history_end - 1
    ):

        a = representations.temporal[t]

        b = representations.graph[t]

        target = occupation[
            t + 1
        ].astype(bool)

        selected = np.flatnonzero(
            target
        )

        absent = np.flatnonzero(
            ~target
        )

        a_selected = a[selected]
        b_selected = b[selected]

        a_absent = a[absent]
        b_absent = b[absent]

        n_selected = len(
            selected
        )

        n_absent = len(
            absent
        )

        sum_a_selected = a_selected.sum(
            axis=0
        )

        sum_b_selected = b_selected.sum(
            axis=0
        )

        sum_a_absent = a_absent.sum(
            axis=0
        )

        sum_b_absent = b_absent.sum(
            axis=0
        )

        selected_cross = (
            b_selected.T
            @ a_selected.conj()
        )

        absent_cross = (
            b_absent.T
            @ a_absent.conj()
        )

        # ---------------------------------------------------------------------
        # Egzaktna suma razlika svih parova unutar sedmorke.
        #
        # sum_(i<j) (b_i-b_j)(a_i-a_j)†
        #
        # = n*sum_i b_i a_i† - sum_i b_i * sum_i a_i†
        # ---------------------------------------------------------------------

        together += (
            n_selected * selected_cross
            - np.outer(
                sum_b_selected,
                np.conjugate(
                    sum_a_selected
                ),
            )
        )

        # ---------------------------------------------------------------------
        # Parovi sa jednim prisutnim i jednim odsutnim brojem.
        # ---------------------------------------------------------------------

        separated += (
            n_absent * selected_cross
            + n_selected * absent_cross
            - np.outer(
                sum_b_selected,
                np.conjugate(
                    sum_a_absent
                ),
            )
            - np.outer(
                sum_b_absent,
                np.conjugate(
                    sum_a_selected
                ),
            )
        )

        together_count += math.comb(
            n_selected,
            2,
        )

        separated_count += (
            n_selected * n_absent
        )

    transitions = (
        history_end - 1
    )

    require(
        together_count
        == transitions * DRAW_PAIR_COUNT,
        "Nisu obradjeni svi zajednicki parovi.",
    )

    require(
        separated_count
        == transitions * DRAW_SIZE
        * (N_NUMBERS - DRAW_SIZE),
        "Nisu obradjeni svi razdvojeni parovi.",
    )

    together /= together_count

    separated /= separated_count

    check_finite(
        together,
        "Together cross operator",
    )

    check_finite(
        separated,
        "Separated cross operator",
    )

    return (
        together,
        separated,
    )


# =============================================================================
# QISKIT FIVE-QUBIT PROCRUSTES CIRCUIT
# =============================================================================
#
# q0,q1,q2 = osam koordinata reprezentacije
# q3       = temporalna ili grafovska reprezentacija
# q4       = zajednički ili razdvojeni operator
#
# Za svaki par:
#
# |Psi> =
#
# |00> |delta_A>
# + |01> |delta_B>
# + |10> |delta_A>
# + |11> |delta_B>
#
# uz odgovarajuću normalizaciju.
#
# U_together i U_separated deluju na temporalne grane.
#
# Hadamard na q3 stvara interferenciju između
# poravnate vremenske i grafovske reprezentacije.
#
# =============================================================================

def build_procrustes_circuit(
    together,
    separated,
):

    check_unitary(
        together,
        "Together alignment",
    )

    check_unitary(
        separated,
        "Separated alignment",
    )

    multiplexed = np.eye(
        HILBERT_DIM,
        dtype=np.complex128,
    )

    multiplexed[
        0:8,
        0:8,
    ] = together

    multiplexed[
        16:24,
        16:24,
    ] = separated

    check_unitary(
        multiplexed,
        "Multiplexed Procrustes gate",
    )

    circuit = QuantumCircuit(
        TOTAL_QUBITS
    )

    circuit.append(
        UnitaryGate(
            multiplexed,
            label="Schonemann",
        ),
        [0, 1, 2, 3, 4],
    )

    circuit.h(3)

    return circuit


# =============================================================================
# QUANTUM ALIGNMENT OBSERVABLE
# =============================================================================
#
# O = Z_condition * Z_view
#
# P00 - P01 - P10 + P11
#
# Meri razliku između dve geometrijske hipoteze.
#
# =============================================================================

def alignment_observable():

    diagonal = np.ones(
        HILBERT_DIM,
        dtype=np.float64,
    )

    diagonal[8:16] = -1.0
    diagonal[16:24] = -1.0

    return np.diag(
        diagonal
    ).astype(np.complex128)


def compile_alignment_block(circuit):

    operator = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128,
    )

    check_unitary(
        operator,
        "Qiskit Procrustes circuit",
    )

    observable = alignment_observable()

    measured = (
        operator.conj().T
        @ observable
        @ operator
    )

    require(
        np.allclose(
            measured,
            measured.conj().T,
            atol=1.0e-10,
            rtol=1.0e-10,
        ),
        "Prediktivni operator nije hermitski.",
    )

    # Iz merenog Qiskit operatora izdvajaju se
    # koherentni blokovi poravnanja.

    together_block = measured[
        8:16,
        0:8,
    ]

    separated_block = measured[
        24:32,
        16:24,
    ]

    alignment_block = (
        together_block
        + separated_block
    )

    check_finite(
        alignment_block,
        "Quantum alignment block",
    )

    return (
        operator,
        alignment_block,
    )


def fit_quantum_model(
    representations,
    occupation,
    history_end,
):

    together_cross, separated_cross = (
        accumulate_cross_operators(
            representations,
            occupation,
            history_end,
        )
    )

    together, singular_together = (
        procrustes_unitary(
            together_cross
        )
    )

    separated, singular_separated = (
        procrustes_unitary(
            separated_cross
        )
    )

    circuit = build_procrustes_circuit(
        together,
        separated,
    )

    operator, alignment_block = (
        compile_alignment_block(
            circuit
        )
    )

    require(
        np.allclose(
            alignment_block,
            together - separated,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Qiskit nije reprodukovao Procrustes interferenciju.",
    )

    return ProcrustesModel(
        together=together,
        separated=separated,
        singular_together=singular_together,
        singular_separated=singular_separated,
        circuit=circuit,
        operator=operator,
        alignment_block=alignment_block,
        transitions=history_end - 1,
    )


# =============================================================================
# DIRECT QISKIT PAIR PREDICTION
# =============================================================================

def direct_quantum_pair(
    temporal_first,
    temporal_second,
    graph_first,
    graph_second,
    circuit,
):

    delta_a = (
        temporal_first
        - temporal_second
    )

    delta_b = (
        graph_first
        - graph_second
    )

    norm_squared = float(
        np.vdot(
            delta_a,
            delta_a,
        ).real
        + np.vdot(
            delta_b,
            delta_b,
        ).real
    )

    # Ako dve reprezentacije ne razlikuju dva kandidata,
    # taj par ne dobija dodatnu prediktivnu prednost.

    if norm_squared <= EPS:
        return 0.0

    amplitudes = np.concatenate(
        (
            delta_a,
            delta_b,
            delta_a,
            delta_b,
        )
    )

    amplitudes /= math.sqrt(
        2.0 * norm_squared
    )

    require(
        abs(
            float(
                np.vdot(
                    amplitudes,
                    amplitudes,
                ).real
            ) - 1.0
        ) < 1.0e-9,
        "Pocetna superpozicija para nije normalizovana.",
    )

    initial = Statevector(
        amplitudes
    )

    evolved = initial.evolve(
        circuit
    )

    probabilities = np.abs(
        evolved.data
    ) ** 2

    require(
        abs(
            float(probabilities.sum())
            - 1.0
        ) < 1.0e-9,
        "Qiskit izlaz para nije normalizovan.",
    )

    p00 = float(
        probabilities[0:8].sum()
    )

    p01 = float(
        probabilities[8:16].sum()
    )

    p10 = float(
        probabilities[16:24].sum()
    )

    p11 = float(
        probabilities[24:32].sum()
    )

    score = (
        p00 - p01 - p10 + p11
    )

    require(
        -1.0 - 1.0e-9
        <= score
        <= 1.0 + 1.0e-9,
        "Neispravno kvantno ocekivanje.",
    )

    return score


# =============================================================================
# VECTORIZED QISKIT EXPECTATION
# =============================================================================
#
# Za prethodno određeni Qiskit operator:
#
# Q_ij =
#
# Re[
#  (B_i-B_j)† (U_together-U_separated) (A_i-A_j)
# ]
#
# /
#
# ( ||A_i-A_j||² + ||B_i-B_j||² )
#
# Računanje preko Gramovih matrica omogućava obradu
# svih 741 parova bez ponavljanja istog kvantnog kola.
#
# =============================================================================

def batch_quantum_scores(
    temporal,
    graph,
    model,
):

    require(
        temporal.shape == graph.shape,
        "Neuskladjene reprezentacije.",
    )

    require(
        temporal.ndim == 3,
        "Neispravna dimenzija reprezentacija.",
    )

    transformed = (
        temporal
        @ model.alignment_block.T
    )

    cross = (
        np.conjugate(graph)
        @ np.swapaxes(
            transformed,
            1,
            2,
        )
    ).real

    diagonal = np.diagonal(
        cross,
        axis1=1,
        axis2=2,
    )

    numerator = (
        diagonal[:, :, None]
        + diagonal[:, None, :]
        - cross
        - np.swapaxes(
            cross,
            1,
            2,
        )
    )

    temporal_gram = (
        np.conjugate(temporal)
        @ np.swapaxes(
            temporal,
            1,
            2,
        )
    ).real

    graph_gram = (
        np.conjugate(graph)
        @ np.swapaxes(
            graph,
            1,
            2,
        )
    ).real

    denominator = (
        4.0
        - 2.0 * temporal_gram
        - 2.0 * graph_gram
    )

    denominator = np.maximum(
        denominator,
        0.0,
    )

    scores = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 1.0e-9,
    )

    # Za skoro identične reprezentacije direktno
    # se računaju razlike radi izbegavanja gubitka
    # numeričke preciznosti prilikom oduzimanja.

    near = (
        denominator[:, PAIR_I, PAIR_J]
        <= 1.0e-7
    )

    rows, pairs = np.nonzero(
        near
    )

    if len(rows) > 0:

        i = PAIR_I[pairs]
        j = PAIR_J[pairs]

        delta_a = (
            temporal[rows, i]
            - temporal[rows, j]
        )

        delta_b = (
            graph[rows, i]
            - graph[rows, j]
        )

        transformed_delta = (
            delta_a
            @ model.alignment_block.T
        )

        local_numerator = np.sum(
            np.conjugate(delta_b)
            * transformed_delta,
            axis=1,
        ).real

        local_denominator = (
            np.sum(
                np.abs(delta_a) ** 2,
                axis=1,
            )
            + np.sum(
                np.abs(delta_b) ** 2,
                axis=1,
            )
        )

        local_scores = np.divide(
            local_numerator,
            local_denominator,
            out=np.zeros_like(local_numerator),
            where=local_denominator > EPS,
        )

        scores[rows, i, j] = local_scores
        scores[rows, j, i] = local_scores

    scores[
        :,
        NUMBER_INDICES,
        NUMBER_INDICES,
    ] = 0.0

    scores = 0.5 * (
        scores
        + np.swapaxes(
            scores,
            1,
            2,
        )
    )

    check_finite(
        scores,
        "Batch quantum scores",
    )

    require(
        np.max(
            np.abs(scores)
        ) <= 1.0 + 1.0e-7,
        "Kvantni skor je izvan dozvoljenog opsega.",
    )

    return np.clip(
        scores,
        -1.0,
        1.0,
    )


# =============================================================================
# DIRECT NEXT QISKIT PREDICTION
# =============================================================================

def direct_next_scores(
    representations,
    model,
):

    temporal = representations.temporal[
        -1
    ]

    graph = representations.graph[
        -1
    ]

    scores = np.zeros(
        (
            N_NUMBERS,
            N_NUMBERS,
        ),
        dtype=np.float64,
    )

    for i, j in zip(
        PAIR_I,
        PAIR_J,
    ):

        value = direct_quantum_pair(
            temporal[i],
            temporal[j],
            graph[i],
            graph[j],
            model.circuit,
        )

        scores[i, j] = value
        scores[j, i] = value

    compiled = batch_quantum_scores(
        temporal[None, :, :],
        graph[None, :, :],
        model,
    )[0]

    require(
        np.allclose(
            scores,
            compiled,
            atol=1.0e-7,
            rtol=1.0e-7,
        ),
        "Direktni Qiskit i kompilovani operator se razlikuju.",
    )

    return scores


# =============================================================================
# JOINT DISTRIBUTION OVER SEVEN NUMBERS
# =============================================================================
#
# Za svaki par:
#
# m_ij = exp(lambda * Q_ij)
#
# Za kombinaciju S od sedam različitih brojeva:
#
# M(S) = sum_(i<j, i,j in S) m_ij / 21
#
# Svaka sedmorka ima 21 unutrašnji par.
#
# P(S) = M(S) / Z
#
# =============================================================================

def pair_masses(
    scores,
    strength,
):

    masses = np.exp(
        strength * scores
    )

    size = masses.shape[-1]

    diagonal = np.arange(
        size
    )

    masses[
        ...,
        diagonal,
        diagonal,
    ] = 0.0

    check_finite(
        masses,
        "Quantum pair masses",
    )

    require(
        np.all(masses >= 0.0),
        "Negativna masa para.",
    )

    return masses


# =============================================================================
# EXACT COMBINATORIAL NORMALIZATION
# =============================================================================
#
# Svaki par (i,j) pojavljuje se u:
#
# C(39-2, 7-2) = C(37,5)
#
# različitih sedmorki.
#
# Zato:
#
# Z = C(37,5) * sum_(i<j) m_ij / 21
#
# Nema aproksimacije particione funkcije.
#
# =============================================================================

def exact_partition(
    masses,
    required=DRAW_SIZE,
):

    size = masses.shape[-1]

    require(
        masses.shape[-2] == size,
        "Nekvadratna matrica masa.",
    )

    require(
        2 <= required <= size,
        "Neispravna kardinalnost.",
    )

    i, j = np.triu_indices(
        size,
        k=1,
    )

    total_pairs = np.sum(
        masses[..., i, j],
        axis=-1,
    )

    multiplicity = math.comb(
        size - 2,
        required - 2,
    )

    internal_pairs = math.comb(
        required,
        2,
    )

    partition = (
        multiplicity
        * total_pairs
        / internal_pairs
    )

    require(
        np.all(partition > 0.0),
        "Nulta particiona funkcija.",
    )

    check_finite(
        partition,
        "Exact joint partition",
    )

    return partition


def target_masses(
    masses,
    targets,
):

    require(
        masses.ndim == 3,
        "Neispravan oblik matrica masa.",
    )

    require(
        targets.shape == masses.shape[:2],
        "Neuskladjene ciljne kombinacije.",
    )

    result = (
        np.einsum(
            "bi,bij,bj->b",
            targets,
            masses,
            targets,
            optimize=True,
        )
        / (2.0 * DRAW_PAIR_COUNT)
    )

    require(
        np.all(result > 0.0),
        "Neispravna masa istorijske sedmorke.",
    )

    return result


def direct_combination_mass(
    numbers,
    masses,
):

    indices = np.asarray(
        numbers,
        dtype=np.int64,
    ) - 1

    block = masses[
        np.ix_(
            indices,
            indices,
        )
    ]

    return float(
        block.sum()
        / (2.0 * math.comb(len(indices), 2))
    )


# =============================================================================
# NEGATIVE LOG LIKELIHOOD
# =============================================================================

def evaluate_strengths(
    representations,
    occupation,
    model,
    target_start,
    target_end,
    strengths,
):

    require(
        1 <= target_start < target_end <= len(occupation),
        "Neispravne granice evaluacije.",
    )

    strengths = tuple(
        strengths
    )

    totals = {
        strength: 0.0
        for strength in strengths
    }

    count = (
        target_end - target_start
    )

    for start in range(
        target_start,
        target_end,
        BATCH_SIZE,
    ):

        end = min(
            start + BATCH_SIZE,
            target_end,
        )

        temporal = representations.temporal[
            start - 1:
            end - 1
        ]

        graph = representations.graph[
            start - 1:
            end - 1
        ]

        targets = occupation[
            start:end
        ]

        scores = batch_quantum_scores(
            temporal,
            graph,
            model,
        )

        for strength in strengths:

            masses = pair_masses(
                scores,
                strength,
            )

            partition = exact_partition(
                masses
            )

            observed = target_masses(
                masses,
                targets,
            )

            log_probability = (
                np.log(observed)
                - np.log(partition)
            )

            check_finite(
                log_probability,
                "Procrustes log probability",
            )

            require(
                np.all(
                    log_probability <= 1.0e-8
                ),
                "Verovatnoca sedmorke veca je od jedan.",
            )

            totals[strength] -= float(
                log_probability.sum()
            )

    return {
        strength: float(
            totals[strength] / count
        )
        for strength in strengths
    }


# =============================================================================
# CHRONOLOGICAL PARAMETER SELECTION
# =============================================================================

def select_parameters(
    occupation,
    temporal_features,
    train_end,
    validation_end,
):

    best_nll = float("inf")
    best_parameters = None

    available = occupation[
        :validation_end
    ]

    temporal = temporal_features[
        :validation_end
    ]

    for graph_decay in GRAPH_DECAYS:

        graph_features = build_graph_features(
            available,
            temporal,
            graph_decay,
        )

        for phase_strength in PHASE_STRENGTHS:

            representations = build_representations(
                temporal,
                graph_features,
                phase_strength,
            )

            model = fit_quantum_model(
                representations,
                available,
                train_end,
            )

            results = evaluate_strengths(
                representations,
                available,
                model,
                train_end,
                validation_end,
                ALIGNMENT_STRENGTHS,
            )

            for strength, nll in results.items():

                if nll < best_nll:

                    best_nll = nll

                    best_parameters = Parameters(
                        graph_decay=graph_decay,
                        phase_strength=phase_strength,
                        alignment_strength=strength,
                    )

    require(
        best_parameters is not None
        and np.isfinite(best_nll),
        "Validacija nije pronasla ispravan model.",
    )

    return (
        best_parameters,
        best_nll,
    )


# =============================================================================
# EXACT GLOBAL MAP
# =============================================================================
#
# Traži se sedmočlani podgraf sa najvećom ukupnom
# unutrašnjom masom svih 21 para.
#
# Dekompozicija:
#
# prva tri člana + poslednja četiri člana
#
# M(S) =
#
# masa tri unutrašnja para prve trojke
# + masa šest unutrašnjih parova četvorke
# + masa dvanaest međusobnih parova.
#
# 3 + 6 + 12 = 21
#
# Svaka kombinacija 7/39 obrađuje se tačno jednom.
#
# =============================================================================

def exact_global_map(
    masses,
    block_size=8192,
):

    size = len(masses)

    require(
        masses.shape == (
            size,
            size,
        ),
        "Neispravna matrica globalnog maksimuma.",
    )

    require(
        size >= DRAW_SIZE,
        "Nedovoljno kandidata.",
    )

    require(
        np.allclose(
            masses,
            masses.T,
            atol=1.0e-10,
            rtol=1.0e-10,
        ),
        "Matrica parova nije simetricna.",
    )

    best_mass = -np.inf
    best_numbers = None

    free_mass = -np.inf
    free_numbers = None

    total_mass = 0.0
    combination_count = 0

    for third in range(
        2,
        size - 4,
    ):

        prefixes = np.asarray(
            list(
                combinations(
                    range(third),
                    2,
                )
            ),
            dtype=np.int64,
        )

        suffixes = np.asarray(
            list(
                combinations(
                    range(
                        third + 1,
                        size,
                    ),
                    4,
                )
            ),
            dtype=np.int64,
        )

        if len(prefixes) == 0:
            continue

        if len(suffixes) == 0:
            continue

        first = prefixes[:, 0]
        second = prefixes[:, 1]

        # Tri unutrašnje veze prve trojke.

        prefix_mass = (
            masses[first, second]
            + masses[first, third]
            + masses[second, third]
        )

        # Prethodno sabrane veze svakog kandidata
        # sa članovima prve trojke.

        prefix_connections = (
            masses[first, :]
            + masses[second, :]
            + masses[third, :][None, :]
        )

        for start in range(
            0,
            len(suffixes),
            block_size,
        ):

            end = min(
                start + block_size,
                len(suffixes),
            )

            suffix = suffixes[
                start:end
            ]

            a = suffix[:, 0]
            b = suffix[:, 1]
            c = suffix[:, 2]
            d = suffix[:, 3]

            # Šest unutrašnjih veza poslednje četvorke.

            suffix_mass = (
                masses[a, b]
                + masses[a, c]
                + masses[a, d]
                + masses[b, c]
                + masses[b, d]
                + masses[c, d]
            )

            # Dvanaest međusobnih veza.

            joint = (
                prefix_mass[:, None]
                + suffix_mass[None, :]
                + prefix_connections[:, a]
                + prefix_connections[:, b]
                + prefix_connections[:, c]
                + prefix_connections[:, d]
            )

            joint /= DRAW_PAIR_COUNT

            check_finite(
                joint,
                "Enumerated Procrustes masses",
            )

            require(
                np.min(joint) > 0.0,
                "Neispravna masa enumerisane kombinacije.",
            )

            total_mass += float(
                joint.sum()
            )

            combination_count += (
                joint.size
            )

            # -----------------------------------------------------------------
            # Neograničeni maksimum.
            # -----------------------------------------------------------------

            flat_free = int(
                np.argmax(joint)
            )

            free_row, free_col = np.unravel_index(
                flat_free,
                joint.shape,
            )

            local_free = float(
                joint[
                    free_row,
                    free_col,
                ]
            )

            local_free_numbers = (
                int(first[free_row]) + 1,
                int(second[free_row]) + 1,
                third + 1,
                int(a[free_col]) + 1,
                int(b[free_col]) + 1,
                int(c[free_col]) + 1,
                int(d[free_col]) + 1,
            )

            if (
                local_free > free_mass
                or (
                    local_free == free_mass
                    and (
                        free_numbers is None
                        or local_free_numbers < free_numbers
                    )
                )
            ):

                free_mass = local_free

                free_numbers = local_free_numbers

            # -----------------------------------------------------------------
            # Najviše četiri uzastopna broja.
            #
            # Za sortiranu sedmorku različitih brojeva:
            #
            # x[i+4] - x[i] == 4
            #
            # egzaktno određuje pet uzastopnih brojeva.
            # -----------------------------------------------------------------

            invalid = (
                (
                    b[None, :]
                    - first[:, None]
                    == 4
                )
                | (
                    c[None, :]
                    - second[:, None]
                    == 4
                )
                | (
                    d[None, :]
                    - third
                    == 4
                )
            )

            allowed = np.where(
                invalid,
                -np.inf,
                joint,
            )

            flat_best = int(
                np.argmax(allowed)
            )

            best_row, best_col = np.unravel_index(
                flat_best,
                allowed.shape,
            )

            local_best = float(
                allowed[
                    best_row,
                    best_col,
                ]
            )

            if not np.isfinite(local_best):
                continue

            local_numbers = (
                int(first[best_row]) + 1,
                int(second[best_row]) + 1,
                third + 1,
                int(a[best_col]) + 1,
                int(b[best_col]) + 1,
                int(c[best_col]) + 1,
                int(d[best_col]) + 1,
            )

            if (
                local_best > best_mass
                or (
                    local_best == best_mass
                    and (
                        best_numbers is None
                        or local_numbers < best_numbers
                    )
                )
            ):

                best_mass = local_best
                best_numbers = local_numbers

    expected_count = math.comb(
        size,
        DRAW_SIZE,
    )

    require(
        combination_count == expected_count,
        f"Obradjeno {combination_count} "
        f"umesto {expected_count} kombinacija.",
    )

    require(
        best_numbers is not None
        and free_numbers is not None,
        "Globalni maksimum nije pronadjen.",
    )

    require(
        np.isfinite(total_mass)
        and total_mass > 0.0,
        "Neispravna ukupna enumerisana masa.",
    )

    return (
        best_numbers,
        float(best_mass),
        free_numbers,
        float(free_mass),
        float(total_mass),
        combination_count,
    )


# =============================================================================
# COMBINATION CHECKS
# =============================================================================

def longest_run(numbers):

    if not numbers:
        return 0

    longest = 1
    current = 1

    for previous, following in zip(
        numbers,
        numbers[1:],
    ):

        if following == previous + 1:

            current += 1

        else:

            current = 1

        longest = max(
            longest,
            current,
        )

    return longest


def verify_combination(numbers):

    require(
        len(numbers) == DRAW_SIZE,
        "NEXT nema sedam brojeva.",
    )

    require(
        len(set(numbers)) == DRAW_SIZE,
        "NEXT sadrzi duplikate.",
    )

    require(
        min(numbers) >= 1
        and max(numbers) <= N_NUMBERS,
        "NEXT je izvan dozvoljenog opsega.",
    )

    require(
        tuple(sorted(numbers)) == numbers,
        "NEXT nije uredjen.",
    )

    require(
        longest_run(numbers) <= MAX_CONSECUTIVE,
        "NEXT ima vise od cetiri uzastopna broja.",
    )


# =============================================================================
# NEXT PREDICTION
# =============================================================================

def predict_next(
    representations,
    model,
    parameters,
):

    # Direktno Qiskit izračunavanje svih 741 parova.

    scores = direct_next_scores(
        representations,
        model,
    )

    masses = pair_masses(
        scores,
        parameters.alignment_strength,
    )

    normalization = float(
        exact_partition(
            masses
        )
    )

    (
        numbers,
        mass,
        free_numbers,
        free_mass,
        enumerated_normalization,
        count,
    ) = exact_global_map(
        masses
    )

    require(
        count == EXPECTED_COMBINATIONS,
        "Nisu obradjene sve kombinacije 7/39.",
    )

    require(
        math.isclose(
            normalization,
            enumerated_normalization,
            rel_tol=1.0e-9,
            abs_tol=1.0e-7,
        ),
        "Kombinatorna i enumerisana normalizacija se razlikuju.",
    )

    verify_combination(
        numbers
    )

    require(
        mass <= free_mass + 1.0e-9,
        "Ograniceni maksimum je veci od neogranicenog.",
    )

    if longest_run(free_numbers) <= MAX_CONSECUTIVE:

        require(
            math.isclose(
                mass,
                free_mass,
                rel_tol=1.0e-9,
                abs_tol=1.0e-9,
            ),
            "Maksimum je promenjen bez aktivnog ogranicenja.",
        )

    direct_mass = direct_combination_mass(
        numbers,
        masses,
    )

    require(
        math.isclose(
            direct_mass,
            mass,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Direktna i MAP masa se razlikuju.",
    )

    log_probability = (
        math.log(mass)
        - math.log(normalization)
    )

    require(
        np.isfinite(log_probability)
        and log_probability <= 1.0e-8,
        "Neispravna NEXT log-verovatnoca.",
    )

    if DETAILS:

        print(
            "Quantum pairs:",
            PAIR_COUNT,
        )

        print(
            "Enumerated combinations:",
            count,
        )

        print(
            "Exact normalization:",
            normalization,
        )

        print(
            "Enumeration normalization:",
            enumerated_normalization,
        )

    return (
        numbers,
        scores,
        masses,
        log_probability,
        free_numbers,
    )


# =============================================================================
# CHRONOLOGICAL SPLIT
# =============================================================================

def chronological_boundaries(n):

    train_end = int(
        n * TRAIN_FRACTION
    )

    validation_end = int(
        n
        * (
            TRAIN_FRACTION
            + VALIDATION_FRACTION
        )
    )

    require(
        2 < train_end < validation_end < n,
        "Neispravna hronoloska podela.",
    )

    return (
        train_end,
        validation_end,
    )


# =============================================================================
# PROCESS SINGLE CSV
# =============================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    occupation = encode_draws(
        draws
    )

    n = len(draws)

    train_end, validation_end = (
        chronological_boundaries(
            n
        )
    )

    temporal_features = build_temporal_features(
        occupation
    )

    # -------------------------------------------------------------------------
    # 1. Hronološka validacija.
    # -------------------------------------------------------------------------

    parameters, validation_nll = select_parameters(
        occupation,
        temporal_features,
        train_end,
        validation_end,
    )

    # -------------------------------------------------------------------------
    # 2. Konstrukcija reprezentacija sa zaključanim parametrima.
    # -------------------------------------------------------------------------

    graph_features = build_graph_features(
        occupation,
        temporal_features,
        parameters.graph_decay,
    )

    representations = build_representations(
        temporal_features,
        graph_features,
        parameters.phase_strength,
    )

    # -------------------------------------------------------------------------
    # 3. Nezavisni test.
    #
    # Učenje operatora koristi samo istoriju pre testa.
    # -------------------------------------------------------------------------

    test_model = fit_quantum_model(
        representations,
        occupation,
        validation_end,
    )

    test_results = evaluate_strengths(
        representations,
        occupation,
        test_model,
        validation_end,
        n,
        (
            parameters.alignment_strength,
        ),
    )

    test_nll = test_results[
        parameters.alignment_strength
    ]

    require(
        np.isfinite(test_nll),
        f"{path.name}: neispravan TEST NLL.",
    )

    # -------------------------------------------------------------------------
    # 4. Završno učenje na svim istorijskim prelazima.
    # -------------------------------------------------------------------------

    final_model = fit_quantum_model(
        representations,
        occupation,
        n,
    )

    require(
        final_model.transitions == n - 1,
        "Nisu obradjeni svi istorijski prelazi.",
    )

    # -------------------------------------------------------------------------
    # 5. NEXT.
    # -------------------------------------------------------------------------

    (
        numbers,
        scores,
        masses,
        log_probability,
        free_numbers,
    ) = predict_next(
        representations,
        final_model,
        parameters,
    )

    if DETAILS:

        print()
        print(path.name)
        print("Kola:", n)
        print("Trening:", train_end)
        print("Validacija:", validation_end - train_end)
        print("Test:", n - validation_end)
        print("Prelazi:", final_model.transitions)

        print(
            "Graph decay:",
            parameters.graph_decay,
        )

        print(
            "Phase strength:",
            parameters.phase_strength,
        )

        print(
            "Alignment strength:",
            parameters.alignment_strength,
        )

        print(
            "Together singular values:",
            final_model.singular_together,
        )

        print(
            "Separated singular values:",
            final_model.singular_separated,
        )

        print(
            "Unitary difference:",
            np.linalg.norm(
                final_model.together
                - final_model.separated
            ),
        )

        print(
            "NEXT log P:",
            log_probability,
        )

        print(
            "Unconstrained MAP:",
            format_numbers(free_numbers),
        )

    return Result(
        filename=path.name,
        validation_nll=validation_nll,
        test_nll=test_nll,
        next_numbers=numbers,
        parameters=parameters,
        next_scores=scores.copy(),
        next_pair_masses=masses.copy(),
        together_operator=final_model.together.copy(),
        separated_operator=final_model.separated.copy(),
        next_log_probability=log_probability,
        unconstrained_next=free_numbers,
        history=draws.copy(),
    )


# =============================================================================
# INTERNAL CHECK: PROCRUSTES RECONSTRUCTION
# =============================================================================

def check_procrustes_reconstruction():

    circuit = QuantumCircuit(
        DATA_QUBITS
    )

    circuit.ry(
        0.71,
        0,
    )

    circuit.rx(
        -0.43,
        1,
    )

    circuit.rz(
        1.17,
        2,
    )

    circuit.cx(
        0,
        1,
    )

    circuit.cx(
        1,
        2,
    )

    expected = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128,
    )

    positive = np.diag(
        np.arange(
            1,
            REPRESENTATION_DIM + 1,
            dtype=np.float64,
        )
    )

    cross = (
        expected @ positive
    )

    recovered, singular_values = (
        procrustes_unitary(
            cross
        )
    )

    require(
        np.allclose(
            expected,
            recovered,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Procrustes nije rekonstruisao poznati operator.",
    )

    require(
        np.all(singular_values > 0.0),
        "Neispravne singularne vrednosti.",
    )


# =============================================================================
# INTERNAL CHECK: TEMPORAL CAUSALITY
# =============================================================================

def check_temporal_causality():

    occupation = np.zeros(
        (
            64,
            N_NUMBERS,
        ),
        dtype=np.float64,
    )

    for t in range(len(occupation)):

        indices = (
            7 * t
            + 5 * np.arange(DRAW_SIZE)
        ) % N_NUMBERS

        occupation[t, indices] = 1.0

    full_temporal = build_temporal_features(
        occupation
    )

    full_graph = build_graph_features(
        occupation,
        full_temporal,
        0.99,
    )

    for cutoff in (
        1,
        5,
        12,
        25,
        48,
    ):

        partial_temporal = build_temporal_features(
            occupation[:cutoff]
        )

        partial_graph = build_graph_features(
            occupation[:cutoff],
            partial_temporal,
            0.99,
        )

        require(
            np.allclose(
                partial_temporal,
                full_temporal[:cutoff],
                atol=1.0e-12,
                rtol=1.0e-12,
            ),
            "Buduci podaci menjaju vremensku reprezentaciju.",
        )

        require(
            np.allclose(
                partial_graph,
                full_graph[:cutoff],
                atol=1.0e-12,
                rtol=1.0e-12,
            ),
            "Buduci podaci menjaju grafovsku reprezentaciju.",
        )


# =============================================================================
# INTERNAL CHECK: CONDITIONAL CROSS OPERATORS
# =============================================================================

def check_cross_operators():

    n = 9

    occupation = np.zeros(
        (
            n,
            N_NUMBERS,
        ),
        dtype=np.float64,
    )

    for t in range(n):

        indices = (
            4 * t
            + 5 * np.arange(DRAW_SIZE)
        ) % N_NUMBERS

        occupation[t, indices] = 1.0

    values = np.arange(
        1,
        n * N_NUMBERS * REPRESENTATION_DIM + 1,
        dtype=np.float64,
    ).reshape(
        n,
        N_NUMBERS,
        REPRESENTATION_DIM,
    )

    temporal = normalize_complex_states(
        np.sin(
            values * 0.17
        )
        + 1j
        * np.cos(
            values * 0.31
        )
    )

    graph = normalize_complex_states(
        np.cos(
            values * 0.23
        )
        + 1j
        * np.sin(
            values * 0.19
        )
    )

    representations = Representations(
        temporal=temporal,
        graph=graph,
    )

    fast_together, fast_separated = (
        accumulate_cross_operators(
            representations,
            occupation,
            n,
        )
    )

    direct_together = np.zeros_like(
        fast_together
    )

    direct_separated = np.zeros_like(
        fast_separated
    )

    together_count = 0
    separated_count = 0

    for t in range(n - 1):

        target = occupation[
            t + 1
        ]

        for i, j in zip(
            PAIR_I,
            PAIR_J,
        ):

            delta_a = (
                temporal[t, i]
                - temporal[t, j]
            )

            delta_b = (
                graph[t, i]
                - graph[t, j]
            )

            cross = np.outer(
                delta_b,
                np.conjugate(
                    delta_a
                ),
            )

            if target[i] and target[j]:

                direct_together += cross
                together_count += 1

            elif target[i] != target[j]:

                direct_separated += cross
                separated_count += 1

    direct_together /= together_count
    direct_separated /= separated_count

    require(
        np.allclose(
            fast_together,
            direct_together,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Zajednicki Procrustes operator nije ispravan.",
    )

    require(
        np.allclose(
            fast_separated,
            direct_separated,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Razdvojeni Procrustes operator nije ispravan.",
    )


# =============================================================================
# INTERNAL CHECK: QISKIT ALIGNMENT
# =============================================================================

def check_quantum_alignment():

    identity = np.eye(
        REPRESENTATION_DIM,
        dtype=np.complex128,
    )

    opposite = -identity

    circuit = build_procrustes_circuit(
        identity,
        opposite,
    )

    first = identity[0]
    second = identity[1]

    score = direct_quantum_pair(
        first,
        second,
        first,
        second,
        circuit,
    )

    require(
        abs(score - 1.0) < 1.0e-9,
        "Potpuno kvantno poravnanje nije ispravno.",
    )

    neutral_circuit = build_procrustes_circuit(
        identity,
        identity,
    )

    neutral_score = direct_quantum_pair(
        first,
        second,
        first,
        second,
        neutral_circuit,
    )

    require(
        abs(neutral_score) < 1.0e-9,
        "Identicni operatori moraju dati neutralnu razliku.",
    )

    zero_score = direct_quantum_pair(
        first,
        first,
        second,
        second,
        circuit,
    )

    require(
        abs(zero_score) < 1.0e-12,
        "Identicne reprezentacije moraju dati neutralan skor.",
    )


# =============================================================================
# INTERNAL CHECK: VECTORIZED QISKIT EXPECTATIONS
# =============================================================================

def check_batch_quantum_scores():

    first_circuit = QuantumCircuit(
        DATA_QUBITS
    )

    first_circuit.ry(
        0.73,
        0,
    )

    first_circuit.rxx(
        1.17,
        0,
        1,
    )

    first_circuit.cx(
        1,
        2,
    )

    second_circuit = QuantumCircuit(
        DATA_QUBITS
    )

    second_circuit.rx(
        -0.52,
        1,
    )

    second_circuit.rzz(
        0.63,
        1,
        2,
    )

    second_circuit.h(0)

    together = np.asarray(
        Operator(first_circuit).data
    )

    separated = np.asarray(
        Operator(second_circuit).data
    )

    circuit = build_procrustes_circuit(
        together,
        separated,
    )

    operator, block = compile_alignment_block(
        circuit
    )

    model = ProcrustesModel(
        together=together,
        separated=separated,
        singular_together=np.ones(
            REPRESENTATION_DIM
        ),
        singular_separated=np.ones(
            REPRESENTATION_DIM
        ),
        circuit=circuit,
        operator=operator,
        alignment_block=block,
        transitions=1,
    )

    values = np.arange(
        1,
        N_NUMBERS * REPRESENTATION_DIM + 1,
        dtype=np.float64,
    ).reshape(
        N_NUMBERS,
        REPRESENTATION_DIM,
    )

    temporal = normalize_complex_states(
        np.sin(
            values * 0.27
        )
        + 1j
        * np.cos(
            values * 0.41
        )
    )

    graph = normalize_complex_states(
        np.cos(
            values * 0.13
        )
        + 1j
        * np.sin(
            values * 0.39
        )
    )

    scores = batch_quantum_scores(
        temporal[None, :, :],
        graph[None, :, :],
        model,
    )[0]

    for i in range(8):

        for j in range(
            i + 1,
            10,
        ):

            actual = direct_quantum_pair(
                temporal[i],
                temporal[j],
                graph[i],
                graph[j],
                circuit,
            )

            expected = float(
                scores[i, j]
            )

            require(
                math.isclose(
                    actual,
                    expected,
                    rel_tol=1.0e-8,
                    abs_tol=1.0e-8,
                ),
                "Direktno i vektorizovano kvantno poravnanje se razlikuju.",
            )


# =============================================================================
# INTERNAL CHECK: EXACT DISTRIBUTION AND GLOBAL MAP
# =============================================================================

def check_exact_distribution():

    size = 12

    indices = np.arange(
        size,
        dtype=np.float64,
    )

    first = indices[:, None]
    second = indices[None, :]

    raw = (
        0.45
        * np.sin(
            0.37 * (first + second)
        )
        + 0.35
        * np.cos(
            0.29 * (first - second)
        )
    )

    masses = np.exp(
        raw
    )

    np.fill_diagonal(
        masses,
        0.0,
    )

    analytical = float(
        exact_partition(
            masses
        )
    )

    (
        numbers,
        mass,
        free_numbers,
        free_mass,
        enumerated,
        count,
    ) = exact_global_map(
        masses
    )

    brute_partition = 0.0

    brute_free = -np.inf
    brute_constrained = -np.inf

    for candidate in combinations(
        range(1, size + 1),
        DRAW_SIZE,
    ):

        candidate_mass = sum(
            masses[i - 1, j - 1]
            for i, j in combinations(
                candidate,
                2,
            )
        ) / DRAW_PAIR_COUNT

        brute_partition += candidate_mass

        brute_free = max(
            brute_free,
            candidate_mass,
        )

        if longest_run(candidate) <= MAX_CONSECUTIVE:

            brute_constrained = max(
                brute_constrained,
                candidate_mass,
            )

    require(
        count == math.comb(
            size,
            DRAW_SIZE,
        ),
        "Neispravan broj enumerisanih kombinacija.",
    )

    require(
        math.isclose(
            analytical,
            brute_partition,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Kombinatorna particija nije ispravna.",
    )

    require(
        math.isclose(
            enumerated,
            brute_partition,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Vektorizovana enumeracija nije ispravna.",
    )

    require(
        math.isclose(
            mass,
            brute_constrained,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Ograniceni Procrustes MAP nije ispravan.",
    )

    require(
        math.isclose(
            free_mass,
            brute_free,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Neograniceni Procrustes MAP nije ispravan.",
    )


# =============================================================================
# INTERNAL CHECK: BOUNDARY CASES
# =============================================================================

def check_boundary_cases():

    size = 12

    masses = np.ones(
        (
            size,
            size,
        ),
        dtype=np.float64,
    )

    np.fill_diagonal(
        masses,
        0.0,
    )

    partition = float(
        exact_partition(
            masses
        )
    )

    require(
        math.isclose(
            partition,
            float(
                math.comb(
                    size,
                    DRAW_SIZE,
                )
            ),
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ),
        "Neispravna granicna normalizacija.",
    )

    # Namerno favorizovana kombinacija 1..7.

    masses[
        :7,
        :7,
    ] = 3.0

    np.fill_diagonal(
        masses,
        0.0,
    )

    (
        numbers,
        mass,
        free_numbers,
        free_mass,
        enumerated,
        count,
    ) = exact_global_map(
        masses
    )

    require(
        free_numbers == (
            1, 2, 3, 4, 5, 6, 7
        ),
        "Pogresan granicni neograniceni maksimum.",
    )

    require(
        longest_run(numbers) <= MAX_CONSECUTIVE,
        "Prekrseno ogranicenje uzastopnih brojeva.",
    )

    # Šest članova jake grupe daje 15 jakih parova.
    # Sedmi član dodaje šest običnih parova.

    expected = (
        15.0 * 3.0 + 6.0
    ) / DRAW_PAIR_COUNT

    require(
        math.isclose(
            mass,
            expected,
            rel_tol=1.0e-10,
            abs_tol=1.0e-10,
        ),
        "Pogresan granicni ograniceni maksimum.",
    )

    require(
        PAIR_COUNT == 741,
        "Pogresan broj parova 39 brojeva.",
    )

    require(
        DRAW_PAIR_COUNT == 21,
        "Pogresan broj parova sedmorke.",
    )

    require(
        EXPECTED_COMBINATIONS == 15380937,
        "Pogresan broj kombinacija 7/39.",
    )


def run_internal_checks():

    check_procrustes_reconstruction()

    check_temporal_causality()

    check_cross_operators()

    check_quantum_alignment()

    check_batch_quantum_scores()

    check_exact_distribution()

    check_boundary_cases()


# =============================================================================
# DUPLICATE NEXT DIAGNOSTICS
# =============================================================================

def check_duplicate_results(results):

    for first, second in combinations(
        results,
        2,
    ):

        if first.next_numbers != second.next_numbers:
            continue

        same_history = np.array_equal(
            first.history,
            second.history,
        )

        together_difference = float(
            np.max(
                np.abs(
                    first.together_operator
                    - second.together_operator
                )
            )
        )

        separated_difference = float(
            np.max(
                np.abs(
                    first.separated_operator
                    - second.separated_operator
                )
            )
        )

        score_difference = float(
            np.max(
                np.abs(
                    first.next_scores
                    - second.next_scores
                )
            )
        )

        first_normalized = (
            first.next_pair_masses
            / first.next_pair_masses.sum()
        )

        second_normalized = (
            second.next_pair_masses
            / second.next_pair_masses.sum()
        )

        distribution_difference = float(
            np.max(
                np.abs(
                    first_normalized
                    - second_normalized
                )
            )
        )

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.filename)
        print(second.filename)

        if same_history:

            print("Ulazne istorije su identicne.")

        elif (
            together_difference < 1.0e-11
            and separated_difference < 1.0e-11
            and distribution_difference < 1.0e-11
        ):

            print("Razlicite istorije daju isti model.")
            print("Proveriti degeneraciju Procrustes operatora.")

        elif distribution_difference < 1.0e-11:

            print("Razliciti operatori daju iste normalizovane mase.")

        else:

            print("Razlicite kvantne raspodele parova.")
            print("Zajednicki MAP maksimum.")

        if DETAILS:

            print(
                "Together difference:",
                together_difference,
            )

            print(
                "Separated difference:",
                separated_difference,
            )

            print(
                "Score difference:",
                score_difference,
            )

            print(
                "Distribution difference:",
                distribution_difference,
            )


# =============================================================================
# OUTPUT
# =============================================================================

def format_numbers(numbers):

    return " ".join(
        f"{number:02d}"
        for number in numbers
    )


def print_header():

    print("=" * 66)
    print("Quantum Schonemann Procrustes V1")
    print("Temporal Geometry | Graph Geometry | Dual Unitary SVD")
    print("Qiskit 5 Qubits | 741 Quantum Pair Alignments")
    print("21-Edge Joint Distribution | Exact Global MAP")
    print("=" * 66)


def print_result(result):

    print()

    print(result.filename)

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.next_numbers)}"
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print_header()

    require(
        len(FILES) == 3,
        "Potrebna su tacno tri CSV fajla.",
    )

    require(
        len(set(FILES)) == 3,
        "CSV putanje moraju biti razlicite.",
    )

    for path in FILES:

        if not path.is_file():

            raise FileNotFoundError(
                f"CSV nije pronadjen: {path}"
            )

    run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    require(
        len(results) == 3,
        "Nisu obradjena sva tri CSV fajla.",
    )

    print()
    print("=" * 66)

    check_duplicate_results(
        results
    )


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Schonemann Procrustes V1
Temporal Geometry | Graph Geometry | Dual Unitary SVD
Qiskit 5 Qubits | 741 Quantum Pair Alignments
21-Edge Joint Distribution | Exact Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.54774093
TEST       | NLL 16.54867009
NEXT       | 05 09 12 14 20 26 32

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.54787008
TEST       | NLL 16.54906159
NEXT       | 01 15 16 22 24 26 37

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.54738023
TEST       | NLL 16.54843612
NEXT       | 06 08 09 14 17 23 32

==================================================================
"""



r"""
Peter Schönemann je 1966. godine predstavio generalizovano rešenje problema Orthogonal Procrustes — optimalnog poravnanja dve reprezentacije uz očuvanje njihove unutrašnje geometrije.

Originalni naučni rad · Članak o primeni u AI
\[
R^*=\underset{R^\dagger R=I}{\arg\min}
\|AR-B\|_F^2
\]

Za moj NEXT:
- Quantum model A uči vremensku geometriju pojavljivanja brojeva.
- Quantum model B uči geometriju zajedničkih pojavljivanja i odnosa između brojeva.
- Unitarni Procrustes operator poravnava njihove kvantne reprezentacije.
- Qiskit interferencija izdvaja zajedničke informacije i neslaganja.
- Zajednička raspodela određuje optimalnu sedmorku.
Unitarno poravnanje može se direktno implementirati kao kvantni operator.

Kvantno prediktivno jezgro bez klasičnog ML regresora. 
Svaki CSV ima svoj nezavisno naučen par reprezentacija.


Povezati vremensku i grafovsku reprezentaciju tako da naučeno poravnanje direktno utiče na NEXT.


Za svaki par brojeva učim dva poravnanja — jedno iz kola u kojima su izvučena oba broja, drugo iz kola u kojima je izvučen samo jedan. 
Qiskit uporedjuje oba poravnanja, a svih 21 par u sedmorki učestvovuje u njenoj oceni.


- Dve nezavisne reprezentacije — vremenska i grafovska.
- Schönemannovo unitarno Procrustes poravnanje preko SVD.
- Dva naučena operatora za zajedničko i razdvojeno pojavljivanje.
- Qiskit sa 5 kubita i koherentnom interferencijom.
- Svih 741 parova brojeva.
- Zajednička raspodela preko 21 para sedmorke.
- Egzaktna normalizacija i globalni MAP.

SVD određuje unitarne operatore, a Qiskit izračunava prediktivne amplitude njihovog međusobnog poravnanja.


Učenje dva različita unitarna poravnanja između vremenske i grafovske geometrije. 
Za NEXT se direktno izvršava 741 Qiskit simulacija parova, a svih 15.380.937 kombinacija ulazi u pretragu maksimuma.

Ugrađene su provere SVD optimalnosti, rekonstrukcije poznatog unitarnog operatora, kvantne interferencije, hronologije, normalizacije i globalnog maksimuma.

Ograničenje V1 je predstavljanje zajedničke raspodele preko parova. 
Interakcije višeg reda nisu zasebno parametrizovane.
"""
