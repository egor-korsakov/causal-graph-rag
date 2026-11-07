"""Curated Causal Benchmark Dataset for Retrieval-Augmented Generation.

Provides a formal benchmark suite of annotated causal reasoning queries based on
'Attention Is All You Need' (Vaswani et al., 2017) and causal graph theory.
Each sample contains:
- query: Natural language question probing causal mechanisms ('Why...', 'How...', 'What caused...').
- query_ru: Localized Russian query string.
- category: The architectural/causal dimension probed.
- category_ru: Localized Russian category string.
- seed_nodes: Starting symptom/concept nodes in the causal graph.
- ground_truth_causes: Set of gold-standard root causes or causal mechanism entities.
- ground_truth_edges: Key causal paths (cause -> effect).
- reference_answer: Ground-truth reference explanation for RAGAS judge evaluation.
- reference_answer_ru: Localized Russian reference explanation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np


@dataclass
class CausalBenchmarkSample:
    """A single annotated causal evaluation sample with bilingual support."""

    sample_id: str
    query: str
    category: str
    seed_nodes: List[str]
    ground_truth_causes: List[str]
    reference_answer: str
    ground_truth_edges: List[Tuple[str, str]] = field(default_factory=list)
    difficulty: str = "medium"  # "direct", "medium", "multi-hop"
    query_ru: Optional[str] = None
    category_ru: Optional[str] = None
    reference_answer_ru: Optional[str] = None

    def get_query(self, lang: Optional[str] = "en") -> str:
        """Return localized query text."""
        if lang and lang.lower().startswith("ru") and self.query_ru:
            return self.query_ru
        return self.query

    def get_category(self, lang: Optional[str] = "en") -> str:
        """Return localized category text."""
        if lang and lang.lower().startswith("ru") and self.category_ru:
            return self.category_ru
        return self.category

    def get_reference_answer(self, lang: Optional[str] = "en") -> str:
        """Return localized reference explanation."""
        if lang and lang.lower().startswith("ru") and self.reference_answer_ru:
            return self.reference_answer_ru
        return self.reference_answer

    def to_dict(self, lang: Optional[str] = None) -> Dict[str, Any]:
        """Convert sample to dictionary with optional localization resolution."""
        return {
            "sample_id": self.sample_id,
            "query": self.get_query(lang) if lang else self.query,
            "category": self.get_category(lang) if lang else self.category,
            "seed_nodes": self.seed_nodes,
            "ground_truth_causes": self.ground_truth_causes,
            "reference_answer": self.get_reference_answer(lang) if lang else self.reference_answer,
            "ground_truth_edges": self.ground_truth_edges,
            "difficulty": self.difficulty,
            "query_ru": self.query_ru,
            "category_ru": self.category_ru,
            "reference_answer_ru": self.reference_answer_ru,
        }

    def evaluate_retrieval(self, retrieved_node_names: List[str], top_k: Optional[int] = None) -> Dict[str, float]:
        """Compute retrieval metrics (Recall@K, Precision@K, MRR, Hit@K) against ground truth causes.

        Parameters
        ----------
        retrieved_node_names : List[str]
            Ordered list of retrieved entity names.
        top_k : int, optional
            Evaluation cutoff. If None, evaluates across all retrieved nodes.

        Returns
        -------
        Dict[str, float]
            Dictionary containing recall, precision, mrr, and hit_at_k.
        """
        k = len(retrieved_node_names) if top_k is None else min(top_k, len(retrieved_node_names))
        preds = retrieved_node_names[:k]
        gold_set = set(self.ground_truth_causes)

        if not gold_set:
            return {"recall": 0.0, "precision": 0.0, "mrr": 0.0, "hit_at_k": 0.0}

        hits = [name for name in preds if name in gold_set]
        recall = len(hits) / len(gold_set)
        precision = len(hits) / k if k > 0 else 0.0
        hit_at_k = 1.0 if len(hits) > 0 else 0.0

        # Mean Reciprocal Rank (rank of first hit)
        mrr = 0.0
        for rank, name in enumerate(preds, 1):
            if name in gold_set:
                mrr = 1.0 / rank
                break

        return {
            "recall": float(recall),
            "precision": float(precision),
            "mrr": float(mrr),
            "hit_at_k": float(hit_at_k),
        }


def get_transformer_causal_dataset() -> List[CausalBenchmarkSample]:
    """Return the curated benchmark suite of 16 causal questions on 'Attention Is All You Need'."""
    samples = [
        # --- Category 1: Parallelization & Sequential Computation ---
        CausalBenchmarkSample(
            sample_id="C-01",
            query="Why did the Transformer architecture achieve faster training and enable massive sequence parallelization?",
            query_ru="Почему архитектура Transformer обеспечила более быстрое обучение и позволила проводить масштабную параллелизацию последовательностей?",
            category="Parallelization & Latency",
            category_ru="Параллелизация и задержка",
            seed_nodes=["Transformer base model", "Parallelizability", "Training time reduction"],
            ground_truth_causes=[
                "Stacked self-attention",
                "Attention mechanisms",
                "Multi-Head Attention",
                "Constant sequential operations",
                "Parallel attention layers",
            ],
            ground_truth_edges=[
                ("Stacked self-attention", "Constant sequential operations"),
                ("Stacked self-attention", "Transformer base model"),
                ("Multi-Head Attention", "Parallel attention layers"),
                ("Transformer base model", "Parallelizability"),
            ],
            reference_answer=(
                "The Transformer eliminates sequential recurrence by using stacked self-attention and "
                "multi-head attention, enabling all token representations to be computed in parallel with "
                "a constant number of sequential operations (O(1))."
            ),
            reference_answer_ru=(
                "Transformer устраняет последовательную рекуррентность за счёт стека слоёв self-attention и "
                "multi-head attention, позволяя вычислять представления всех токенов параллельно за константное "
                "число последовательных операций (O(1))."
            ),
            difficulty="multi-hop",
        ),
        CausalBenchmarkSample(
            sample_id="C-02",
            query="What inherent property of recurrent neural networks precluded parallelization within training examples?",
            query_ru="Какое внутреннее свойство рекуррентных нейросетей препятствовало параллелизации внутри обучающих примеров?",
            category="Parallelization & Latency",
            category_ru="Параллелизация и задержка",
            seed_nodes=["Preclusion of parallelization within training examples", "Recurrent neural networks"],
            ground_truth_causes=[
                "Inherently sequential nature of recurrent models",
                "Sequential nature of hidden states",
            ],
            ground_truth_edges=[
                ("Inherently sequential nature of recurrent models", "Preclusion of parallelization within training examples"),
                ("Sequential nature of hidden states", "Preclusion of parallelization within training examples"),
            ],
            reference_answer=(
                "Recurrent models generate a sequence of hidden states h_t as a function of the previous hidden state "
                "h_{t-1} and position t, which is inherently sequential and prevents parallelization across time steps."
            ),
            reference_answer_ru=(
                "Рекуррентные модели вычисляют последовательность скрытых состояний h_t как функцию от предыдущего "
                "состояния h_{t-1} и позиции t, что принципиально последовательно и исключает параллелизацию по временным шагам."
            ),
            difficulty="direct",
        ),
        CausalBenchmarkSample(
            sample_id="C-03",
            query="How does self-attention minimize the maximum path length between distant signals in a sequence?",
            query_ru="Как механизм self-attention минимизирует максимальную длину пути между удалёнными сигналами в последовательности?",
            category="Parallelization & Latency",
            category_ru="Параллелизация и задержка",
            seed_nodes=["Maximum path length O(1)", "Following long-distance dependencies"],
            ground_truth_causes=[
                "Stacked self-attention",
                "Attention mechanisms",
                "Encoder self-attention",
            ],
            ground_truth_edges=[
                ("Stacked self-attention", "Maximum path length O(1)"),
                ("Attention mechanisms", "Following long-distance dependencies"),
            ],
            reference_answer=(
                "In self-attention, any two positions in a sequence are connected by a constant O(1) path length, "
                "whereas recurrent layers require O(n) steps and convolutional layers require O(log_k(n)) or O(n/k) steps."
            ),
            reference_answer_ru=(
                "В self-attention любые две позиции последовательности связаны путём константной длины O(1), "
                "тогда как рекуррентные слои требуют O(n) шагов, а свёрточные — O(log_k(n)) или O(n/k) шагов."
            ),
            difficulty="direct",
        ),

        # --- Category 2: Gradient Flow, Scaling & Softmax Dynamics ---
        CausalBenchmarkSample(
            sample_id="C-04",
            query="Why does scaled dot-product attention divide by the square root of d_k, and what failure mode does it prevent?",
            query_ru="Почему масштабированное скалярное произведение (scaled dot-product attention) делится на квадратный корень из d_k, и какой сбой это предотвращает?",
            category="Gradient Stability & Scaling",
            category_ru="Градиентная стабильность и масштабирование",
            seed_nodes=["Scaled Dot-Product Attention", "Scaled dot-product attention"],
            ground_truth_causes=[
                "Scaling factor of 1/√dk",
                "Multi-Head Attention",
            ],
            ground_truth_edges=[
                ("Scaling factor of 1/√dk", "Scaled Dot-Product Attention"),
                ("Scaled Dot-Product Attention", "Multi-Head Attention"),
            ],
            reference_answer=(
                "For large key dimensions d_k, dot products grow large in magnitude, pushing the softmax function "
                "into regions with extremely small gradients. Dividing by sqrt(d_k) counteracts this growth and prevents gradient vanishing."
            ),
            reference_answer_ru=(
                "При больших размерностях ключей d_k скалярные произведения сильно возрастают по величине, сдвигая "
                "функцию softmax в области с экспоненциально малыми градиентами. Деление на sqrt(d_k) нейтрализует этот рост "
                "и предотвращает затухание градиентов."
            ),
            difficulty="direct",
        ),
        CausalBenchmarkSample(
            sample_id="C-05",
            query="What causal mechanism ensures signal variance preservation and gradient flow through deep encoder layers?",
            query_ru="Какой причинный механизм обеспечивает сохранение дисперсии сигнала и прохождение градиента через глубокие слои энкодера?",
            category="Gradient Stability & Scaling",
            category_ru="Градиентная стабильность и масштабирование",
            seed_nodes=["Encoder stack", "Transformer base model"],
            ground_truth_causes=[
                "Residual connection",
                "Layer normalization",
                "Position-wise Feed-Forward Networks",
            ],
            ground_truth_edges=[
                ("Residual connection", "Layer normalization"),
                ("Layer normalization", "Encoder stack"),
                ("Residual connection", "Transformer base model"),
            ],
            reference_answer=(
                "Each sub-layer employs a residual connection followed by layer normalization (LayerNorm(x + Sublayer(x))), "
                "ensuring that gradient signals pass unimpeded through residual shortcuts across all stacked layers."
            ),
            reference_answer_ru=(
                "Каждый подслой использует остаточную связь (residual connection) с последующей нормализацией слоёв "
                "(LayerNorm(x + Sublayer(x))), благодаря чему градиентные сигналы беспрепятственно распространяются "
                "через остаточные пути сквозь все слои стека."
            ),
            difficulty="multi-hop",
        ),

        # --- Category 3: Multi-Head Subspace Representation ---
        CausalBenchmarkSample(
            sample_id="C-06",
            query="Why is multi-head attention beneficial compared to performing a single attention function with full dimensionality?",
            query_ru="Почему multi-head attention выгоднее выполнения одной функции внимания со всей размерностью?",
            category="Multi-Head Representation",
            category_ru="Многоголовое представление",
            seed_nodes=["Multi-Head Attention", "Attention heads"],
            ground_truth_causes=[
                "Parallel attention functions",
                "Learned linear projections",
                "Linear projections of queries keys and values",
                "Reduced dimension of each head",
            ],
            ground_truth_edges=[
                ("Learned linear projections", "Multi-Head Attention"),
                ("Parallel attention functions", "Multi-Head Attention"),
                ("Reduced dimension of each head", "Multi-Head Attention"),
            ],
            reference_answer=(
                "Multi-head attention allows the model to jointly attend to information from different representation subspaces "
                "at different positions, preventing a single attention head from averaging away distinct semantic relationships."
            ),
            reference_answer_ru=(
                "Multi-head attention позволяет модели совместно фокусироваться на информации из различных подпространств "
                "представлений в разных позициях, предотвращая усреднение разнородных семантических отношений одной головкой внимания."
            ),
            difficulty="medium",
        ),
        CausalBenchmarkSample(
            sample_id="C-07",
            query="What allows multi-head attention to maintain the same total computational cost as single-head attention?",
            query_ru="Что позволяет multi-head attention сохранять ту же совокупную вычислительную сложность, что и single-head attention?",
            category="Multi-Head Representation",
            category_ru="Многоголовое представление",
            seed_nodes=["Multi-Head Attention", "Reduced dimension of each head"],
            ground_truth_causes=[
                "Reduced dimension of each head",
                "Linear projections of queries keys and values",
            ],
            ground_truth_edges=[
                ("Reduced dimension of each head", "Multi-Head Attention"),
            ],
            reference_answer=(
                "By projecting queries, keys, and values into h heads with reduced dimensionality d_k = d_v = d_model / h, "
                "the total computational cost across all heads remains identical to single-head attention with full dimensionality."
            ),
            reference_answer_ru=(
                "Благодаря проецированию запросов, ключей и значений в h головок с уменьшенной размерностью d_k = d_v = d_model / h, "
                "суммарные вычислительные затраты по всем головкам остаются идентичными одноглавому вниманию полной размерности."
            ),
            difficulty="direct",
        ),

        # --- Category 4: Positional Information & Sequence Order ---
        CausalBenchmarkSample(
            sample_id="C-08",
            query="Since the Transformer contains neither recurrence nor convolution, how does it inject sequence order information?",
            query_ru="Поскольку Transformer не содержит ни рекуррентности, ни свёрток, как в него внедряется информация о порядке последовательности?",
            category="Positional Encoding",
            category_ru="Позиционное кодирование",
            seed_nodes=["Positional Encoding", "Sequence order information"],
            ground_truth_causes=[
                "Sine and cosine functions of different frequencies",
                "Parameter-free position representation",
                "Sinusoidal Positional Encoding",
            ],
            ground_truth_edges=[
                ("Sine and cosine functions of different frequencies", "Positional Encoding"),
                ("Positional Encoding", "Sequence order information"),
                ("Sinusoidal Positional Encoding", "Transformer base model"),
            ],
            reference_answer=(
                "The model adds sinusoidal positional encodings (using sine and cosine functions of geometric frequencies) "
                "to the input embeddings at the bases of the encoder and decoder stacks."
            ),
            reference_answer_ru=(
                "Модель добавляет синусоидальные позиционные кодирования (на основе функций sin и cos геометрических частот) "
                "к входным эмбеддингам в основаниях стеков энкодера и декодера."
            ),
            difficulty="medium",
        ),
        CausalBenchmarkSample(
            sample_id="C-09",
            query="Why did the authors choose fixed sinusoidal positional encodings over learned positional embeddings?",
            query_ru="Почему авторы выбрали фиксированные синусоидальные позиционные кодирования вместо обучаемых позиционных эмбеддингов?",
            category="Positional Encoding",
            category_ru="Позиционное кодирование",
            seed_nodes=["Sinusoidal Positional Encoding", "Extrapolation to sequence lengths longer than those encountered during training"],
            ground_truth_causes=[
                "Sinusoidal Positional Encoding",
                "Parameter-free position representation",
                "Ability to learn to attend by relative positions",
            ],
            ground_truth_edges=[
                ("Sinusoidal Positional Encoding", "Extrapolation to sequence lengths longer than those encountered during training"),
            ],
            reference_answer=(
                "Sinusoidal encodings allow the model to extrapolate to sequence lengths longer than those seen during training, "
                "and permit PE_{pos+k} to be represented as a linear function of PE_{pos}."
            ),
            reference_answer_ru=(
                "Синусоидальные кодирования позволяют модели экстраполировать на длины последовательностей, превышающие "
                "встреченные при обучении, и позволяют выражать PE_{pos+k} как линейную функцию от PE_{pos}."
            ),
            difficulty="direct",
        ),

        # --- Category 5: Autoregressive Decoding & Masking ---
        CausalBenchmarkSample(
            sample_id="C-10",
            query="How does the decoder prevent positions from attending to subsequent future positions during generation?",
            query_ru="Как декодер предотвращает обращение позиций к последующим будущим позициям при генерации?",
            category="Autoregressive Decoding",
            category_ru="Авторегрессионное декодирование",
            seed_nodes=["Decoder", "Auto-regressive property"],
            ground_truth_causes=[
                "Masked multi-head attention",
                "Prevention of leftward information flow",
                "Setting subsequent positions to -infinity before softmax",
            ],
            ground_truth_edges=[
                ("Scaled Dot-Product Attention", "Prevention of leftward information flow"),
                ("Auto-regressive property", "Decoder"),
            ],
            reference_answer=(
                "The self-attention sub-layer in the decoder stack is masked by setting the attention scores of subsequent positions "
                "to -infinity prior to the softmax step, strictly enforcing autoregressive generation."
            ),
            reference_answer_ru=(
                "Подслой self-attention в стеке декодера маскируется установкой значений внимания последующих позиций "
                "в -бесконечность до шага softmax, строго гарантируя авторегрессионное свойство генерации."
            ),
            difficulty="medium",
        ),

        # --- Category 6: Regularization & Training Techniques ---
        CausalBenchmarkSample(
            sample_id="C-11",
            query="How does label smoothing affect the model's perplexity and accuracy during training?",
            query_ru="Как сглаживание меток (label smoothing) влияет на перплексию и точность модели при обучении?",
            category="Regularization & Training",
            category_ru="Регуляризация и обучение",
            seed_nodes=["Label Smoothing", "BLEU score"],
            ground_truth_causes=[
                "Label Smoothing",
                "Model uncertainty learning",
            ],
            ground_truth_edges=[
                ("Label Smoothing", "BLEU score"),
                ("Label Smoothing", "Perplexity"),
                ("Label Smoothing", "Accuracy"),
            ],
            reference_answer=(
                "Label smoothing with eps_ls = 0.1 hurts perplexity because the model learns to be more uncertain, "
                "but it consistently improves accuracy and final BLEU scores."
            ),
            reference_answer_ru=(
                "Сглаживание меток с eps_ls = 0.1 ухудшает показатель перплексии, так как модель учится быть более неуверенной, "
                "однако стабильно улучшает итоговую точность и метрику BLEU."
            ),
            difficulty="direct",
        ),
        CausalBenchmarkSample(
            sample_id="C-12",
            query="What regularization methods were applied to prevent overfitting in the Transformer?",
            query_ru="Какие методы регуляризации применялись для предотвращения переобучения в Transformer?",
            category="Regularization & Training",
            category_ru="Регуляризация и обучение",
            seed_nodes=["Residual Dropout", "Model regularization"],
            ground_truth_causes=[
                "Residual Dropout",
                "Label Smoothing",
            ],
            ground_truth_edges=[
                ("Residual Dropout", "Model regularization"),
                ("Residual Dropout", "Transformer base model"),
            ],
            reference_answer=(
                "The model uses residual dropout applied to sub-layer outputs and embedding sums, "
                "along with label smoothing during training to prevent over-confident predictions."
            ),
            reference_answer_ru=(
                "Модель использует residual dropout, применяемый к выходам подслоёв и суммам эмбеддингов, "
                "вместе со сглаживанием меток при обучении для исключения самоуверенных предсказаний."
            ),
            difficulty="direct",
        ),

        # --- Category 7: Translation Performance & Convergence ---
        CausalBenchmarkSample(
            sample_id="C-13",
            query="What factors directly contributed to the state-of-the-art BLEU score on English-to-German and English-to-French?",
            query_ru="Какие факторы непосредственно повлияли на получение state-of-the-art оценки BLEU на парах English-to-German и English-to-French?",
            category="Empirical Performance",
            category_ru="Эмпирическая производительность",
            seed_nodes=["BLEU score", "Translation quality"],
            ground_truth_causes=[
                "Transformer base model",
                "Multi-Head Attention",
                "Label Smoothing",
                "Beam search with beam size of 4",
                "Length penalty α = 06",
            ],
            ground_truth_edges=[
                ("Transformer base model", "BLEU score"),
                ("Multi-Head Attention", "BLEU score"),
                ("Label Smoothing", "BLEU score"),
                ("Beam search with beam size of 4", "Translation quality"),
            ],
            reference_answer=(
                "The state-of-the-art BLEU scores resulted from the combination of multi-head attention, "
                "label smoothing, checkpoint averaging, and beam search with length penalty alpha = 0.6."
            ),
            reference_answer_ru=(
                "Рекордные значения BLEU были достигнуты благодаря сочетанию multi-head attention, "
                "сглаживания меток, усреднения чекпоинтов и лучевого поиска (beam search) со штрафом за длину alpha = 0.6."
            ),
            difficulty="multi-hop",
        ),
        CausalBenchmarkSample(
            sample_id="C-14",
            query="Why did the Transformer outperform convolutional sequence-to-sequence models such as ByteNet and ConvS2S?",
            query_ru="Почему Transformer превзошёл свёрточные модели последовательностей (ByteNet и ConvS2S)?",
            category="Architectural Comparison",
            category_ru="Сравнение архитектур",
            seed_nodes=["ConvS2S", "ByteNet", "Goal of reducing sequential computation"],
            ground_truth_causes=[
                "Stacked self-attention",
                "Constant sequential operations",
                "Maximum path length O(1)",
            ],
            ground_truth_edges=[
                ("Stacked self-attention", "Constant sequential operations"),
                ("Goal of reducing sequential computation", "ConvS2S"),
            ],
            reference_answer=(
                "Convolutional models require O(log_k(n)) or O(n/k) layers to relate distant positions, "
                "whereas self-attention relates any two positions in a constant O(1) number of operations."
            ),
            reference_answer_ru=(
                "Свёрточным моделям требуется O(log_k(n)) или O(n/k) слоёв для связи удалённых позиций, "
                "тогда как self-attention связывает любые две позиции за постоянное число операций O(1)."
            ),
            difficulty="medium",
        ),
        CausalBenchmarkSample(
            sample_id="C-15",
            query="What is the role of the position-wise feed-forward network in each encoder layer?",
            query_ru="Какова роль position-wise feed-forward сети в каждом слое энкодера?",
            category="Sub-layer Architecture",
            category_ru="Архитектура подслоёв",
            seed_nodes=["Encoder stack", "Point-wise fully connected layers"],
            ground_truth_causes=[
                "Position-wise Feed-Forward Networks",
                "Point-wise fully connected layers",
                "Linear transformation with ReLU activation",
            ],
            ground_truth_edges=[
                ("Position-wise Feed-Forward Networks", "Encoder stack"),
                ("Point-wise fully connected layers", "Transformer base model"),
            ],
            reference_answer=(
                "Each layer contains a fully connected feed-forward network applied to each position separately and identically, "
                "consisting of two linear transformations with a ReLU activation: FFN(x) = max(0, xW1 + b1)W2 + b2."
            ),
            reference_answer_ru=(
                "Каждый слой содержит полносвязную feed-forward сеть, применяемую к каждой позиции раздельно и одинаково, "
                "состоящую из двух линейных преобразований с активацией ReLU: FFN(x) = max(0, xW1 + b1)W2 + b2."
            ),
            difficulty="direct",
        ),
        CausalBenchmarkSample(
            sample_id="C-16",
            query="How does checkpoint averaging improve the final translation performance of the model?",
            query_ru="Как усреднение чекпоинтов (checkpoint averaging) улучшает итоговую точность перевода модели?",
            category="Training & Checkpointing",
            category_ru="Обучение и чекпоинты",
            seed_nodes=["Transformer base model", "Translation quality"],
            ground_truth_causes=[
                "averaging the last 5 checkpoints",
                "Transformer base model",
            ],
            ground_truth_edges=[
                ("averaging the last 5 checkpoints", "Transformer base model"),
                ("Transformer base model", "Translation quality"),
            ],
            reference_answer=(
                "For base models, the authors averaged the last 5 checkpoints (written at 10-minute intervals), "
                "which stabilizes parameter estimates and boosts BLEU score without retraining."
            ),
            reference_answer_ru=(
                "Для базовых моделей авторы усредняли последние 5 чекпоинтов (сохраняемых с 10-минутными интервалами), "
                "что стабилизирует оценки параметров и повышает оценку BLEU без повторного обучения."
            ),
            difficulty="direct",
        ),
    ]
    return samples
