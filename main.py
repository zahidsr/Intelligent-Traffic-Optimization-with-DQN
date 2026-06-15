import sys
import os
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')  # GUI backend gerektirmeyen mod
import matplotlib.pyplot as plt
from collections import deque

# PyTorch Deep Learning
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# PyQt5 GUI
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QPushButton,
    QVBoxLayout, QHBoxLayout, QLabel, QSpinBox,
    QDoubleSpinBox, QGroupBox, QGridLayout, QFileDialog,
    QMessageBox, QSplitter, QFrame, QProgressBar, QSizePolicy
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QRect, QPoint
from PyQt5.QtGui import (QPainter, QColor, QFont, QPen, QBrush,
                         QPainterPath, QLinearGradient, QRadialGradient)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Trafik Fazları
PHASES = {
    0: {"name": "NS-Düz",  "green": ["N", "S"], "color": QColor(50, 205, 50)},
    1: {"name": "EW-Düz",  "green": ["E", "W"], "color": QColor(50, 205, 50)},
    2: {"name": "NS-Sol",  "green": ["N_left", "S_left"], "color": QColor(255, 165, 0)},
    3: {"name": "EW-Sol",  "green": ["E_left", "W_left"], "color": QColor(255, 165, 0)},
}

DIR_COLORS = {
    "N": QColor(70, 130, 200),
    "S": QColor(70, 130, 200),
    "E": QColor(200, 100, 70),
    "W": QColor(200, 100, 70),
}

# =====================
# TRAFIK ORTAMI (MDP)
# =====================
class TrafficIntersectionEnv:
    """
    4-yollu kavşak trafik simülasyon ortamı.

    State Uzayı (9 boyut):
        [0]: Kuzey kuyruğu (normalize)
        [1]: Güney kuyruğu (normalize)
        [2]: Doğu kuyruğu  (normalize)
        [3]: Batı kuyruğu  (normalize)
        [4-7]: Aktif faz one-hot
        [8]: Faz süresi (normalize)

    Action Uzayı (4 eylem):
        0: NS-Düz yeşil  1: EW-Düz yeşil
        2: NS-Sol yeşil  3: EW-Sol yeşil

    Reward:
        r = -Σ(kuyruk_i) / max_kuyruk  (beklemeyi minimize et)
             + geçen_araç * 2.0         (akışı teşvik et)
             - faz_değişim * 1.0        (gereksiz değişimi cezalandır)
    """

    MAX_QUEUE   = 20    # Yön başına max araç sayısı
    MAX_STEPS   = 500   # Episode uzunluğu
    ARRIVAL_RATE = 0.3  # Her adımda araç gelme olasılığı
    MIN_GREEN   = 3     # Minimum yeşil faz süresi (adım)
    MAX_GREEN   = 20    # Maximum yeşil faz süresi (adım)

    def __init__(self):
        self.state_dim  = 9
        self.action_dim = 4
        self.reset()

    def reset(self):
        """Ortamı sıfırla, başlangıç state'ini döndür."""
        # Araç kuyrukları: N, S, E, W
        self.queues = {d: random.randint(0, 5) for d in ["N", "S", "E", "W"]}
        self.current_phase    = 0
        self.phase_duration   = 0
        self.steps            = 0
        self.done             = False
        self.total_passed     = 0
        self.total_wait       = 0
        self.phase_changes    = 0
        self.episode_reward   = 0.0

        # İstatistik geçmişi (GUI için)
        self.reward_history   = []
        self.queue_history    = []
        self.throughput_history = []
        return self._get_state()

    def _get_state(self):
        """9 boyutlu state vektörü oluştur."""
        state = np.zeros(self.state_dim, dtype=np.float32)
        # [0-3]: Normalize kuyruklar
        dirs = ["N", "S", "E", "W"]
        for i, d in enumerate(dirs):
            state[i] = self.queues[d] / self.MAX_QUEUE
        # [4-7]: One-hot faz
        state[4 + self.current_phase] = 1.0
        # [8]: Normalize faz süresi
        state[8] = min(self.phase_duration, self.MAX_GREEN) / self.MAX_GREEN
        return state

    def step(self, action):
        """
        Bir adım simüle et.
        action: 0-3 arası trafik fazı seçimi
        Döndürür: (next_state, reward, done, info)
        """
        if self.done:
            return self._get_state(), 0.0, True, {}

        self.steps += 1
        prev_phase = self.current_phase
        phase_changed = (action != self.current_phase)

        # Minimum yeşil süresine saygı — çok kısa değişimi engelle
        if phase_changed and self.phase_duration < self.MIN_GREEN:
            action = self.current_phase  # Değişimi engelle
            phase_changed = False

        # Faz güncelle
        if phase_changed:
            self.current_phase  = action
            self.phase_duration = 0
            self.phase_changes += 1
        else:
            self.phase_duration += 1

        # Araç varışları (Poisson benzeri)
        arrived = 0
        for d in ["N", "S", "E", "W"]:
            arrival = np.random.binomial(3, self.ARRIVAL_RATE)
            self.queues[d] = min(self.queues[d] + arrival, self.MAX_QUEUE)
            arrived += arrival

        # Yeşil fazda araç geçişi
        passed = 0
        green_dirs = PHASES[self.current_phase]["green"]
        for gd in green_dirs:
            direction = gd.replace("_left", "")
            if direction in self.queues and self.queues[direction] > 0:
                # Yeşil fazda 2 araç geçebilir
                n_pass = min(self.queues[direction], 2)
                self.queues[direction] -= n_pass
                passed += n_pass

        self.total_passed += passed

        # Toplam kuyruk
        total_queue = sum(self.queues.values())
        self.total_wait += total_queue

        # Reward hesapla
        reward = (
            - total_queue / (self.MAX_QUEUE * 4)   # Bekleme cezası
            + passed * 0.5                          # Geçiş ödülü
            - (1.0 if phase_changed else 0.0) * 0.2 # Gereksiz değişim cezası
        )

        self.episode_reward += reward

        # Geçmiş kaydet (GUI için)
        self.reward_history.append(reward)
        self.queue_history.append(total_queue)
        self.throughput_history.append(passed)

        # Episode bitişi
        if self.steps >= self.MAX_STEPS:
            self.done = True

        info = {
            "total_queue": total_queue,
            "passed": passed,
            "phase": self.current_phase,
            "phase_duration": self.phase_duration,
            "phase_changed": phase_changed,
        }
        return self._get_state(), reward, self.done, info

    def get_stats(self):
        """Episode istatistiklerini döndür."""
        return {
            "total_passed":    self.total_passed,
            "total_wait":      self.total_wait,
            "phase_changes":   self.phase_changes,
            "avg_queue":       np.mean(self.queue_history) if self.queue_history else 0,
            "episode_reward":  self.episode_reward,
        }


# =====================
#REPLAY BUFFER
# =====================
class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay Buffer (Schaul et al., 2016).
    TD hatası büyük olan deneyimlere daha sık örnekleme yapar.
    """

    def __init__(self, capacity=10000, alpha=0.6, beta_start=0.4, beta_frames=50000):
        self.capacity    = capacity
        self.alpha       = alpha       # Öncelik üsteli
        self.beta_start  = beta_start  # Başlangıç IS ağırlığı
        self.beta_frames = beta_frames
        self.frame       = 1

        self.buffer      = []
        self.priorities  = np.zeros(capacity, dtype=np.float32)
        self.pos         = 0

    @property
    def beta(self):
        """Annealed beta değeri."""
        return min(1.0, self.beta_start + (1.0 - self.beta_start) * (self.frame / self.beta_frames))

    def push(self, state, action, reward, next_state, done):
        """Deneyimi buffer'a ekle."""
        max_prio = self.priorities[:len(self.buffer)].max() if self.buffer else 1.0
        exp = (state, action, reward, next_state, done)

        if len(self.buffer) < self.capacity:
            self.buffer.append(exp)
        else:
            self.buffer[self.pos] = exp

        self.priorities[self.pos] = max_prio
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size):
        """Önceliğe göre batch örnekle."""
        n = len(self.buffer)
        if n == 0:
            return None

        prios = self.priorities[:n]
        probs = prios ** self.alpha
        probs /= probs.sum()

        indices = np.random.choice(n, batch_size, p=probs, replace=False)
        samples = [self.buffer[i] for i in indices]

        # Importance Sampling ağırlıkları
        total = n
        weights = (total * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        self.frame += 1

        states, actions, rewards, next_states, dones = zip(*samples)
        return (
            torch.FloatTensor(np.array(states)).to(DEVICE),
            torch.LongTensor(np.array(actions)).to(DEVICE),
            torch.FloatTensor(np.array(rewards)).to(DEVICE),
            torch.FloatTensor(np.array(next_states)).to(DEVICE),
            torch.BoolTensor(np.array(dones)).to(DEVICE),
            torch.FloatTensor(weights).to(DEVICE),
            indices,
        )

    def update_priorities(self, indices, td_errors):
        """TD hatalarına göre öncelikleri güncelle."""
        for idx, err in zip(indices, td_errors):
            self.priorities[idx] = abs(err) + 1e-5

    def __len__(self):
        return len(self.buffer)


# =====================
# DUELING DQN SİNİR AĞI
# =====================
class DuelingDQN(nn.Module):
    """
    Dueling Network Mimarisi (Wang et al., 2016).
    Q(s,a) = V(s) + A(s,a) - mean(A(s,a'))
    Bu mimari, state değerini ve action avantajını ayrı öğrenir.
    """

    def __init__(self, state_dim, action_dim):
        super(DuelingDQN, self).__init__()

        # Ortak özellik çıkarma katmanları
        self.feature = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )

        # Value stream: V(s) — state değerini öğren
        self.value_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        # Advantage stream: A(s,a) — her aksiyonun avantajını öğren
        self.advantage_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

        # Ağırlık başlatma
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        features = self.feature(x)
        value     = self.value_stream(features)        # [B, 1]
        advantage = self.advantage_stream(features)    # [B, A]
        # Dueling kombinasyonu
        q = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q


# =====================
# DQN AJAN
# =====================
class DQNAgent:
    """
    Double + Dueling DQN Ajanı.
    Prioritized Experience Replay ile eğitim.
    """

    def __init__(self, state_dim, action_dim,
                 lr=1e-3, gamma=0.95, epsilon=1.0,
                 epsilon_min=0.01, epsilon_decay=0.995,
                 batch_size=64, buffer_size=10000,
                 target_update_freq=200):

        self.state_dim    = state_dim
        self.action_dim   = action_dim
        self.gamma        = gamma
        self.epsilon      = epsilon
        self.epsilon_min  = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size   = batch_size
        self.target_update_freq = target_update_freq
        self.step_count   = 0
        self.loss_history = []

        # Ana ve hedef ağlar
        self.q_network     = DuelingDQN(state_dim, action_dim).to(DEVICE)
        self.target_network = DuelingDQN(state_dim, action_dim).to(DEVICE)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=200, gamma=0.9)

        # Prioritized Replay Buffer
        self.buffer = PrioritizedReplayBuffer(
            capacity=buffer_size,
            alpha=0.6,
            beta_start=0.4,
            beta_frames=50000,
        )

    def select_action(self, state, training=True):
        """Epsilon-greedy politikası ile eylem seç."""
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            self.q_network.eval()
            q_values = self.q_network(state_t)
            self.q_network.train()
            return q_values.argmax(dim=1).item()

    def remember(self, state, action, reward, next_state, done):
        """Deneyimi buffer'a kaydet."""
        self.buffer.push(state, action, reward, next_state, done)

    def learn(self):
        """Bir öğrenme adımı gerçekleştir."""
        if len(self.buffer) < self.batch_size:
            return None

        result = self.buffer.sample(self.batch_size)
        if result is None:
            return None

        states, actions, rewards, next_states, dones, weights, indices = result

        # Current Q values
        current_q = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Double DQN: Ana ağ ile en iyi aksiyon seç, hedef ağ ile değerlendir
        with torch.no_grad():
            best_actions = self.q_network(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_network(next_states).gather(1, best_actions).squeeze(1)
            target_q = rewards + (self.gamma * next_q * ~dones)

        # TD hataları (öncelik güncellemesi için)
        td_errors = (target_q - current_q).detach().abs().cpu().numpy()
        self.buffer.update_priorities(indices, td_errors)

        # IS ağırlıklı Huber Loss
        loss = (weights * F.smooth_l1_loss(current_q, target_q, reduction='none')).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.step_count += 1
        self.loss_history.append(loss.item())

        # Target ağını güncelle
        if self.step_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return loss.item()

    def decay_epsilon(self):
        """Epsilon'ı azalt."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def get_q_values(self, state):
        """Mevcut state için Q değerlerini döndür."""
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            return self.q_network(state_t).squeeze().cpu().numpy()

    def save(self, filepath):
        torch.save({
            'q_network':     self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer':     self.optimizer.state_dict(),
            'epsilon':       self.epsilon,
            'step_count':    self.step_count,
            'loss_history':  self.loss_history,
        }, filepath)

    def load(self, filepath):
        checkpoint = torch.load(filepath, map_location=DEVICE)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon     = checkpoint.get('epsilon', self.epsilon_min)
        self.step_count  = checkpoint.get('step_count', 0)
        self.loss_history = checkpoint.get('loss_history', [])


# =====================
# EĞİTİM THREAD'İ
# =====================
class TrainingThread(QThread):
    """Eğitimi arka planda çalıştıran QThread."""
    progress   = pyqtSignal(int, float, int, float, dict)  # ep, reward, steps, eps, stats
    state_update = pyqtSignal()
    finished   = pyqtSignal(list, list, list)               # rewards, queues, throughputs

    def __init__(self, env, agent, num_episodes, mode="fast", delay=0.05,
                 update_interval=10):
        super().__init__()
        self.env            = env
        self.agent          = agent
        self.num_episodes   = num_episodes
        self.mode           = mode
        self.delay          = delay
        self.update_interval = update_interval
        self.running        = True

    def run(self):
        all_rewards    = []
        all_avg_queues = []
        all_throughputs = []

        for episode in range(self.num_episodes):
            if not self.running:
                break

            state = self.env.reset()
            total_reward = 0.0
            step_counter = 0

            if self.mode == "human":
                self.state_update.emit()

            while not self.env.done and self.running:
                action = self.agent.select_action(state, training=True)
                next_state, reward, done, info = self.env.step(action)
                self.agent.remember(state, action, reward, next_state, done)
                self.agent.learn()

                state         = next_state
                total_reward += reward
                step_counter += 1

                if self.mode == "human":
                    self.state_update.emit()
                    QThread.msleep(int(self.delay * 1000))
                elif self.mode == "fast" and step_counter % self.update_interval == 0:
                    self.state_update.emit()

            stats = self.env.get_stats()
            all_rewards.append(total_reward)
            all_avg_queues.append(stats["avg_queue"])
            all_throughputs.append(stats["total_passed"])

            self.agent.decay_epsilon()
            self.state_update.emit()
            self.progress.emit(
                episode + 1, total_reward, self.env.steps,
                self.agent.epsilon, stats
            )

        self.finished.emit(all_rewards, all_avg_queues, all_throughputs)

    def stop(self):
        self.running = False


# =====================
# KAVŞAK GÖRSEL BİLEŞENİ
# =====================
class IntersectionWidget(QWidget):
    """
    4-yollu kavşak animasyon widget'ı.
    Araçları, ışıkları ve kuyrukları gerçek zamanlı çizer.
    """

    def __init__(self, env, parent=None):
        super().__init__(parent)
        self.env = env
        self.setMinimumSize(420, 420)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w = self.width()
        h = self.height()
        cx = w // 2
        cy = h // 2
        road_w = min(w, h) // 5

        # ── Arka plan ──
        painter.fillRect(0, 0, w, h, QColor(30, 34, 45))

        # ── Yollar ──
        road_color = QColor(55, 60, 75)
        painter.fillRect(cx - road_w // 2, 0, road_w, h, road_color)       # dikey yol
        painter.fillRect(0, cy - road_w // 2, w, road_w, road_color)        # yatay yol

        # ── Kavşak merkezi ──
        painter.fillRect(cx - road_w // 2, cy - road_w // 2, road_w, road_w, QColor(45, 50, 62))

        # ── Yol çizgileri ──
        pen = QPen(QColor(220, 200, 80, 120), 2, Qt.DashLine)
        painter.setPen(pen)
        painter.drawLine(cx, 0, cx, cy - road_w // 2)
        painter.drawLine(cx, cy + road_w // 2, cx, h)
        painter.drawLine(0, cy, cx - road_w // 2, cy)
        painter.drawLine(cx + road_w // 2, cy, w, cy)

        painter.setPen(Qt.NoPen)

        # ── Trafik ışıkları ──
        self._draw_lights(painter, cx, cy, road_w)

        # ── Araç kuyrukları ──
        self._draw_queues(painter, cx, cy, road_w, w, h)

        # ── Faz etiketi ──
        painter.setPen(QColor(220, 220, 240))
        font = QFont("Segoe UI", 10, QFont.Bold)
        painter.setFont(font)
        phase_name = PHASES[self.env.current_phase]["name"]
        painter.drawText(QRect(0, h - 30, w, 30),
                         Qt.AlignCenter,
                         f"Aktif Faz: {phase_name}  |  Süre: {self.env.phase_duration} adım")

    def _get_light_color(self, direction):
        """Verilen yönün ışık rengini döndür."""
        green_dirs = PHASES[self.env.current_phase]["green"]
        for gd in green_dirs:
            if direction in gd:
                return QColor(60, 220, 80)   # yeşil
        return QColor(220, 60, 60)            # kırmızı

    def _draw_lights(self, painter, cx, cy, road_w):
        """Kavşak köşelerine trafik ışıkları çiz."""
        light_size = max(10, road_w // 6)
        offset = road_w // 2 + 8

        positions = {
            "N": (cx - offset - light_size, cy - offset - light_size * 2),
            "S": (cx + offset, cy + offset + light_size),
            "E": (cx + offset + light_size, cy - offset - light_size * 2),
            "W": (cx - offset - light_size * 2, cy + offset + light_size),
        }

        for direction, (lx, ly) in positions.items():
            color = self._get_light_color(direction)
            # Işık gövdesi
            painter.setBrush(QBrush(QColor(30, 30, 40)))
            painter.setPen(QPen(QColor(80, 80, 100), 1))
            painter.drawRoundedRect(lx, ly, light_size, light_size * 2, 3, 3)
            # Işık
            glow = QRadialGradient(lx + light_size // 2, ly + light_size // 2,
                                   light_size // 2)
            glow.setColorAt(0, color.lighter(150))
            glow.setColorAt(1, color)
            painter.setBrush(QBrush(glow))
            painter.setPen(Qt.NoPen)
            margin = 2
            painter.drawEllipse(lx + margin, ly + margin,
                                 light_size - margin * 2, light_size - margin * 2)

    def _draw_queues(self, painter, cx, cy, road_w, w, h):
        """Yön başına araç kuyruklarını çiz."""
        car_size = max(8, road_w // 8)
        gap      = car_size + 3
        offset   = road_w // 2 + 4

        configs = {
            "N": dict(
                start_x=cx - car_size // 2,
                start_y=cy - offset - car_size,
                dx=0, dy=-gap, color=DIR_COLORS["N"]
            ),
            "S": dict(
                start_x=cx - car_size // 2,
                start_y=cy + offset,
                dx=0, dy=gap, color=DIR_COLORS["S"]
            ),
            "E": dict(
                start_x=cx + offset,
                start_y=cy - car_size // 2,
                dx=gap, dy=0, color=DIR_COLORS["E"]
            ),
            "W": dict(
                start_x=cx - offset - car_size,
                start_y=cy - car_size // 2,
                dx=-gap, dy=0, color=DIR_COLORS["W"]
            ),
        }

        for direction, cfg in configs.items():
            count = self.env.queues.get(direction, 0)
            color = cfg["color"]
            for i in range(count):
                x = cfg["start_x"] + cfg["dx"] * i
                y = cfg["start_y"] + cfg["dy"] * i
                # Sınır kontrolü
                if not (0 <= x <= w - car_size and 0 <= y <= h - car_size):
                    break
                grad = QLinearGradient(x, y, x + car_size, y + car_size)
                grad.setColorAt(0, color.lighter(140))
                grad.setColorAt(1, color.darker(120))
                painter.setBrush(QBrush(grad))
                painter.setPen(QPen(color.darker(160), 1))
                painter.drawRoundedRect(x, y, car_size, car_size, 2, 2)

            # Kuyruk sayısı etiketi
            lx = cfg["start_x"] + cfg["dx"] * max(count, 1)
            ly = cfg["start_y"] + cfg["dy"] * max(count, 1)
            painter.setPen(QColor(255, 230, 100))
            font = QFont("Segoe UI", 8, QFont.Bold)
            painter.setFont(font)
            painter.drawText(
                QRect(int(lx) - 10, int(ly) - 4, 40, 16),
                Qt.AlignLeft,
                f"{direction}:{count}"
            )


# =====================
# BİLGİ PANELİ
# =====================
class InfoPanel(QWidget):
    """Eğitim istatistiklerini gösteren sağ panel."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(8, 8, 8, 8)

        self.setStyleSheet("""
            QWidget { background: #1e2230; color: #c8d0e0; }
            QGroupBox {
                font: bold 10pt 'Segoe UI';
                color: #8ab4f8;
                border: 1px solid #3a4060;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 8px;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; }
            QLabel { font: 9pt 'Segoe UI'; color: #c8d0e0; }
            QLabel#value { color: #7dd3fc; font-weight: bold; }
            QProgressBar {
                border: 1px solid #3a4060; border-radius: 4px;
                background: #131825; text-align: center; color: #c8d0e0;
                font: 8pt 'Segoe UI'; height: 14px;
            }
            QProgressBar::chunk { background: qlineargradient(
                x1:0,y1:0,x2:1,y2:0,
                stop:0 #3b82f6, stop:1 #8b5cf6); border-radius: 3px; }
        """)

        # ── Eğitim İlerlemesi ──
        ep_box = QGroupBox("📈 Eğitim İlerlemesi")
        ep_lay = QGridLayout(ep_box)
        ep_lay.setHorizontalSpacing(12)
        ep_lay.setVerticalSpacing(4)

        self._ep_label   = self._make_pair(ep_lay, 0, "Episode:")
        self._rew_label  = self._make_pair(ep_lay, 1, "Ödül:")
        self._eps_label  = self._make_pair(ep_lay, 2, "Epsilon:")
        self._step_label = self._make_pair(ep_lay, 3, "Adım:")
        self._loss_label = self._make_pair(ep_lay, 4, "Loss:")

        self.ep_bar = QProgressBar()
        self.ep_bar.setValue(0)
        ep_lay.addWidget(self.ep_bar, 5, 0, 1, 2)
        layout.addWidget(ep_box)

        # ── Episode İstatistikleri ──
        stat_box = QGroupBox("🚗 Episode İstatistikleri")
        stat_lay = QGridLayout(stat_box)
        stat_lay.setHorizontalSpacing(12)
        stat_lay.setVerticalSpacing(4)

        self._passed_label    = self._make_pair(stat_lay, 0, "Geçen Araç:")
        self._wait_label      = self._make_pair(stat_lay, 1, "Top. Bekleme:")
        self._changes_label   = self._make_pair(stat_lay, 2, "Faz Değişimi:")
        self._avg_queue_label = self._make_pair(stat_lay, 3, "Ort. Kuyruk:")
        layout.addWidget(stat_box)

        # ── Anlık Kavşak Durumu ──
        queue_box = QGroupBox("🟢 Anlık Kuyruklar")
        queue_lay = QGridLayout(queue_box)
        queue_lay.setHorizontalSpacing(12)
        queue_lay.setVerticalSpacing(4)

        self._n_label = self._make_pair(queue_lay, 0, "Kuzey (N):")
        self._s_label = self._make_pair(queue_lay, 1, "Güney (S):")
        self._e_label = self._make_pair(queue_lay, 2, "Doğu (E):")
        self._w_label = self._make_pair(queue_lay, 3, "Batı (W):")
        self._phase_label = self._make_pair(queue_lay, 4, "Aktif Faz:")
        layout.addWidget(queue_box)

        # ── Q-Değerleri ──
        q_box = QGroupBox("🧠 Q-Değerleri (Anlık)")
        q_lay = QGridLayout(q_box)
        q_lay.setHorizontalSpacing(12)
        q_lay.setVerticalSpacing(4)

        self._q0_label = self._make_pair(q_lay, 0, "NS-Düz:")
        self._q1_label = self._make_pair(q_lay, 1, "EW-Düz:")
        self._q2_label = self._make_pair(q_lay, 2, "NS-Sol:")
        self._q3_label = self._make_pair(q_lay, 3, "EW-Sol:")
        layout.addWidget(q_box)

        layout.addStretch()
        self.status_label = QLabel("Hazır")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setStyleSheet("color: #a3e635; font-weight: bold; font-size: 9pt;")
        layout.addWidget(self.status_label)

    def _make_pair(self, layout, row, text):
        lbl_key = QLabel(text)
        lbl_val = QLabel("—")
        lbl_val.setObjectName("value")
        lbl_val.setStyleSheet("color: #7dd3fc; font-weight: bold;")
        layout.addWidget(lbl_key, row, 0)
        layout.addWidget(lbl_val, row, 1)
        return lbl_val

    def update_training(self, episode, total_ep, reward, steps, epsilon, loss=None):
        self._ep_label.setText(f"{episode} / {total_ep}")
        self._rew_label.setText(f"{reward:.2f}")
        self._eps_label.setText(f"{epsilon:.4f}")
        self._step_label.setText(str(steps))
        self._loss_label.setText(f"{loss:.5f}" if loss is not None else "—")
        if total_ep > 0:
            self.ep_bar.setValue(int(episode / total_ep * 100))

    def update_stats(self, stats):
        self._passed_label.setText(str(stats.get("total_passed", 0)))
        self._wait_label.setText(str(stats.get("total_wait", 0)))
        self._changes_label.setText(str(stats.get("phase_changes", 0)))
        self._avg_queue_label.setText(f"{stats.get('avg_queue', 0):.2f}")

    def update_queues(self, env):
        self._n_label.setText(str(env.queues.get("N", 0)))
        self._s_label.setText(str(env.queues.get("S", 0)))
        self._e_label.setText(str(env.queues.get("E", 0)))
        self._w_label.setText(str(env.queues.get("W", 0)))
        self._phase_label.setText(PHASES[env.current_phase]["name"])

    def update_q_values(self, q_vals):
        if q_vals is not None and len(q_vals) == 4:
            labels = [self._q0_label, self._q1_label, self._q2_label, self._q3_label]
            best = int(np.argmax(q_vals))
            for i, (lbl, v) in enumerate(zip(labels, q_vals)):
                color = "#22d3ee" if i == best else "#7dd3fc"
                prefix = "★ " if i == best else ""
                lbl.setStyleSheet(f"color: {color}; font-weight: bold;")
                lbl.setText(f"{prefix}{v:.3f}")

    def set_status(self, msg, color="#a3e635"):
        self.status_label.setText(msg)
        self.status_label.setStyleSheet(
            f"color: {color}; font-weight: bold; font-size: 9pt;")

    def clear_training(self):
        self.ep_bar.setValue(0)
        for lbl in [self._ep_label, self._rew_label, self._eps_label,
                    self._step_label, self._loss_label]:
            lbl.setText("—")


# =====================
# PARAMETRE PANELİ
# =====================
class ParamPanel(QGroupBox):
    """Hiperparametre ayar paneli."""

    def __init__(self, parent=None):
        super().__init__("⚙️ Hiperparametreler", parent)
        self._build()
        self.setStyleSheet("""
            QGroupBox {
                font: bold 10pt 'Segoe UI'; color: #8ab4f8;
                border: 1px solid #3a4060; border-radius: 8px;
                margin-top: 10px; padding-top: 8px;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; }
            QLabel { font: 9pt 'Segoe UI'; color: #c8d0e0; }
            QSpinBox, QDoubleSpinBox {
                background: #131825; color: #c8d0e0;
                border: 1px solid #3a4060; border-radius: 4px;
                padding: 2px 6px; font: 9pt 'Segoe UI';
            }
        """)

    def _build(self):
        lay = QGridLayout(self)
        lay.setHorizontalSpacing(10)
        lay.setVerticalSpacing(6)

        def spin(lo, hi, val, dec=None, step=None):
            if dec is not None:
                w = QDoubleSpinBox()
                w.setDecimals(dec)
                if step:
                    w.setSingleStep(step)
            else:
                w = QSpinBox()
            w.setRange(lo, hi)
            w.setValue(val)
            return w

        params = [
            ("Episodes:",     spin(10, 5000, 300)),
            ("LR:",           spin(0.0001, 0.01, 0.001, dec=4, step=0.0001)),
            ("Gamma:",        spin(0.8, 0.999, 0.95, dec=3, step=0.005)),
            ("Epsilon:",      spin(0.1, 1.0, 1.0, dec=2, step=0.1)),
            ("Epsilon Min:",  spin(0.001, 0.1, 0.01, dec=3, step=0.005)),
            ("Eps Decay:",    spin(0.990, 0.9999, 0.995, dec=4, step=0.001)),
            ("Batch Size:",   spin(16, 512, 64)),
            ("Buffer Size:",  spin(1000, 50000, 10000)),
            ("Target Update:", spin(50, 1000, 200)),
        ]
        self.widgets = {}
        for row, (label, widget) in enumerate(params):
            lay.addWidget(QLabel(label), row, 0)
            lay.addWidget(widget, row, 1)
            self.widgets[label] = widget

    def get_params(self):
        def v(key):
            w = self.widgets[key]
            return w.value()
        return {
            "num_episodes":       int(v("Episodes:")),
            "lr":                 v("LR:"),
            "gamma":              v("Gamma:"),
            "epsilon":            v("Epsilon:"),
            "epsilon_min":        v("Epsilon Min:"),
            "epsilon_decay":      v("Eps Decay:"),
            "batch_size":         int(v("Batch Size:")),
            "buffer_size":        int(v("Buffer Size:")),
            "target_update_freq": int(v("Target Update:"),),
        }

    def set_enabled(self, enabled):
        for w in self.widgets.values():
            w.setEnabled(enabled)


# =====================
# ANA PENCERE
# =====================
class MainWindow(QMainWindow):
    """
    TrafficLightOptimizationDQN Ana Penceresi.
    """

    BUTTON_STYLE = """
        QPushButton {{
            background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
                stop:0 {c1}, stop:1 {c2});
            color: white; border: none; border-radius: 6px;
            padding: 7px 14px; font: bold 9pt 'Segoe UI';
            min-width: 100px;
        }}
        QPushButton:hover {{ background: {ch}; }}
        QPushButton:disabled {{ background: #2a2f42; color: #555; }}
    """

    def __init__(self):
        super().__init__()
        self.env    = TrafficIntersectionEnv()
        self.agent  = None
        self.model_trained  = False
        self.training_thread = None
        self.ai_timer       = None
        self.game_mode      = None
        self._last_stats    = {}

        self.setWindowTitle("🚦 Traffic Light Optimization — DQN")
        self.setMinimumSize(1100, 680)
        self._apply_dark_theme()
        self._build_ui()
        self._create_fresh_agent()
        self.update_ui()

    # ── Tema ──────────────────────────────────────────────────────────────
    def _apply_dark_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #131825; color: #c8d0e0; }
            QStatusBar { background: #0f1320; color: #6b7080; font: 8pt 'Segoe UI'; }
            QSplitter::handle { background: #2a2f42; width: 2px; }
            QMessageBox { background: #1e2230; color: #c8d0e0; }
        """)

    # ── UI İnşası ─────────────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # ── Sol: Kavşak + Kontrol ──
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setSpacing(8)
        left_layout.setContentsMargins(0, 0, 0, 0)

        # Başlık
        title_lbl = QLabel("🚦 Trafik Işığı Optimizasyonu — Deep Q-Network")
        title_lbl.setAlignment(Qt.AlignCenter)
        title_lbl.setStyleSheet(
            "font: bold 13pt 'Segoe UI'; color: #8ab4f8; padding: 4px 0;")
        left_layout.addWidget(title_lbl)

        # Kavşak widget
        self.intersection = IntersectionWidget(self.env)
        self.intersection.setMinimumSize(380, 380)
        left_layout.addWidget(self.intersection, 1)

        # Kontrol butonları
        left_layout.addWidget(self._build_control_panel())
        left_layout.addWidget(self._build_mode_panel())

        root.addWidget(left_widget, 3)

        # ── Orta: Parametre paneli ──
        mid_widget = QWidget()
        mid_layout = QVBoxLayout(mid_widget)
        mid_layout.setSpacing(8)
        mid_layout.setContentsMargins(0, 0, 0, 0)

        self.param_panel = ParamPanel()
        mid_layout.addWidget(self.param_panel)
        mid_layout.addStretch()

        root.addWidget(mid_widget, 2)

        # ── Sağ: Bilgi paneli ──
        self.info_panel = InfoPanel()
        root.addWidget(self.info_panel, 2)

        # Status bar
        self.statusBar().showMessage(
            f"Hazır  |  Device: {DEVICE}  |  State: {self.env.state_dim}D  |  Action: {self.env.action_dim}")

    def _btn(self, text, c1, c2, ch, slot):
        btn = QPushButton(text)
        btn.setStyleSheet(self.BUTTON_STYLE.format(c1=c1, c2=c2, ch=ch))
        btn.clicked.connect(slot)
        return btn

    def _build_control_panel(self):
        box = QGroupBox("🎮 Kontrol")
        box.setStyleSheet("""
            QGroupBox { font: bold 10pt 'Segoe UI'; color: #8ab4f8;
                border: 1px solid #3a4060; border-radius: 8px;
                margin-top: 10px; padding: 6px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; }
        """)
        lay = QHBoxLayout(box)
        lay.setSpacing(8)

        self.train_btn = self._btn(
            "▶ Eğit", "#1d6fdb", "#1557b0", "#3b8fef", self.start_training)
        self.stop_btn  = self._btn(
            "⏹ Durdur", "#b91c1c", "#991b1b", "#ef4444", self.stop_training)
        self.reset_btn = self._btn(
            "↺ Sıfırla", "#374151", "#1f2937", "#4b5563", self.reset_all)
        self.save_btn  = self._btn(
            "💾 Kaydet", "#065f46", "#047857", "#10b981", self.save_model)
        self.load_btn  = self._btn(
            "📂 Yükle", "#4c1d95", "#6d28d9", "#8b5cf6", self.load_model)

        self.stop_btn.setEnabled(False)
        self.save_btn.setEnabled(False)

        for btn in [self.train_btn, self.stop_btn, self.reset_btn,
                    self.save_btn, self.load_btn]:
            lay.addWidget(btn)

        return box

    def _build_mode_panel(self):
        box = QGroupBox("🕹️ Oyun Modu")
        box.setStyleSheet("""
            QGroupBox { font: bold 10pt 'Segoe UI'; color: #8ab4f8;
                border: 1px solid #3a4060; border-radius: 8px;
                margin-top: 10px; padding: 6px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; }
        """)
        lay = QHBoxLayout(box)
        lay.setSpacing(8)

        self.ai_btn    = self._btn(
            "🤖 AI ile Oyna", "#0f766e", "#0d9488", "#14b8a6", self.start_ai_play)
        self.human_btn = self._btn(
            "🖱️ Manuel Oyna", "#92400e", "#b45309", "#f59e0b", self.start_human_play)
        self.stop_game_btn = self._btn(
            "⏸ Modu Durdur", "#374151", "#1f2937", "#6b7280", self.stop_game)

        self.ai_btn.setEnabled(False)
        self.stop_game_btn.setEnabled(False)

        for btn in [self.ai_btn, self.human_btn, self.stop_game_btn]:
            lay.addWidget(btn)

        return box

    # ── Ajan ──────────────────────────────────────────────────────────────
    def _create_fresh_agent(self, params=None):
        if params is None:
            params = self.param_panel.get_params() if hasattr(self, 'param_panel') else {}
        self.agent = DQNAgent(
            state_dim=self.env.state_dim,
            action_dim=self.env.action_dim,
            lr=params.get("lr", 1e-3),
            gamma=params.get("gamma", 0.95),
            epsilon=params.get("epsilon", 1.0),
            epsilon_min=params.get("epsilon_min", 0.01),
            epsilon_decay=params.get("epsilon_decay", 0.995),
            batch_size=params.get("batch_size", 64),
            buffer_size=params.get("buffer_size", 10000),
            target_update_freq=params.get("target_update_freq", 200),
        )

    # ── Eğitim ────────────────────────────────────────────────────────────
    def start_training(self):
        if self.training_thread and self.training_thread.isRunning():
            return

        params = self.param_panel.get_params()
        self._create_fresh_agent(params)
        self.env.reset()
        self.model_trained = False

        self.training_thread = TrainingThread(
            env=self.env,
            agent=self.agent,
            num_episodes=params["num_episodes"],
            mode="fast",
            update_interval=20,
        )
        self.training_thread.progress.connect(self._on_progress)
        self.training_thread.state_update.connect(self.update_ui)
        self.training_thread.finished.connect(self._on_training_finished)

        self.train_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.save_btn.setEnabled(False)
        self.ai_btn.setEnabled(False)
        self.param_panel.set_enabled(False)
        self.info_panel.clear_training()
        self.info_panel.set_status("Eğitim sürüyor...", "#facc15")
        self._total_episodes = params["num_episodes"]

        self.training_thread.start()
        self.statusBar().showMessage(
            f"Eğitim başladı — {params['num_episodes']} episode  |  "
            f"LR={params['lr']}  Gamma={params['gamma']}")

    def _on_progress(self, episode, reward, steps, epsilon, stats):
        self._last_stats = stats
        last_loss = (self.agent.loss_history[-1]
                     if self.agent.loss_history else None)
        self.info_panel.update_training(
            episode, self._total_episodes, reward, steps, epsilon, last_loss)
        self.info_panel.update_stats(stats)
        self.statusBar().showMessage(
            f"Episode {episode}/{self._total_episodes}  |  "
            f"Ödül={reward:.2f}  Geçen={stats.get('total_passed',0)}  "
            f"ε={epsilon:.4f}")

    def _on_training_finished(self, all_rewards, all_avg_queues, all_throughputs):
        self.train_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.ai_btn.setEnabled(True)
        self.save_btn.setEnabled(True)
        self.param_panel.set_enabled(True)
        self.model_trained = True
        self.training_thread = None

        avg_r  = np.mean(all_rewards[-100:]) if all_rewards else 0
        avg_q  = np.mean(all_avg_queues[-100:]) if all_avg_queues else 0
        avg_tp = np.mean(all_throughputs[-100:]) if all_throughputs else 0

        self.info_panel.set_status("✅ Eğitim Tamamlandı!", "#4ade80")
        self.statusBar().showMessage(
            f"Eğitim tamamlandı  |  Son-100 Ort. Ödül={avg_r:.2f}  "
            f"Ort. Kuyruk={avg_q:.2f}  Ort. Throughput={avg_tp:.1f}")

        # Grafik kaydet
        self._save_training_plots(all_rewards, all_avg_queues, all_throughputs)

        msg = (
            f"Eğitim Tamamlandı!\n\n"
            f"Toplam Episode    : {len(all_rewards)}\n"
            f"Son 100 Ort. Ödül : {avg_r:.2f}\n"
            f"Son 100 Ort. Kuyruk: {avg_q:.2f}\n"
            f"Son 100 Throughput: {avg_tp:.1f}\n\n"
            f"Eğitim grafiği 'training_results.png' olarak kaydedildi.\n"
            f"'AI ile Oyna' butonu ile modeli test edebilirsiniz."
        )
        QMessageBox.information(self, "Eğitim Tamamlandı", msg)

    def _save_training_plots(self, rewards, avg_queues, throughputs):
        """4'lü grafik paneli kaydet."""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            fig.patch.set_facecolor('#131825')
            for ax in axes.flat:
                ax.set_facecolor('#1e2230')
                ax.tick_params(colors='#c8d0e0')
                ax.xaxis.label.set_color('#c8d0e0')
                ax.yaxis.label.set_color('#c8d0e0')
                ax.title.set_color('#8ab4f8')
                for spine in ax.spines.values():
                    spine.set_edgecolor('#3a4060')

            rewards_arr     = np.array(rewards)
            queues_arr      = np.array(avg_queues)
            throughputs_arr = np.array(throughputs)
            x = np.arange(len(rewards_arr))

            window = min(50, max(5, len(rewards_arr) // 10))

            def ma(arr):
                if len(arr) < window:
                    return arr, np.arange(len(arr))
                kernel = np.ones(window) / window
                return np.convolve(arr, kernel, mode='valid'), np.arange(window - 1, len(arr))

            # 1. Episode Ödülleri
            ax = axes[0, 0]
            ax.plot(x, rewards_arr, alpha=0.25, color='#3b82f6', linewidth=0.8)
            r_ma, r_x = ma(rewards_arr)
            ax.plot(r_x, r_ma, color='#60a5fa', linewidth=2, label=f'{window}-Ep Ort.')
            ax.set_title('Episode Ödülleri')
            ax.set_xlabel('Episode'); ax.set_ylabel('Toplam Ödül')
            ax.legend(facecolor='#1e2230', labelcolor='#c8d0e0')
            ax.grid(True, alpha=0.2)

            # 2. Ortalama Kuyruk
            ax = axes[0, 1]
            ax.plot(x, queues_arr, alpha=0.25, color='#f97316', linewidth=0.8)
            q_ma, q_x = ma(queues_arr)
            ax.plot(q_x, q_ma, color='#fb923c', linewidth=2, label=f'{window}-Ep Ort.')
            ax.set_title('Ortalama Kuyruk Uzunluğu')
            ax.set_xlabel('Episode'); ax.set_ylabel('Ort. Araç Sayısı')
            ax.legend(facecolor='#1e2230', labelcolor='#c8d0e0')
            ax.grid(True, alpha=0.2)

            # 3. Throughput (Geçen Araç)
            ax = axes[1, 0]
            ax.plot(x, throughputs_arr, alpha=0.25, color='#22c55e', linewidth=0.8)
            t_ma, t_x = ma(throughputs_arr)
            ax.plot(t_x, t_ma, color='#4ade80', linewidth=2, label=f'{window}-Ep Ort.')
            ax.set_title('Episode Throughput (Geçen Araç)')
            ax.set_xlabel('Episode'); ax.set_ylabel('Toplam Geçen Araç')
            ax.legend(facecolor='#1e2230', labelcolor='#c8d0e0')
            ax.grid(True, alpha=0.2)

            # 4. Loss geçmişi
            ax = axes[1, 1]
            if self.agent.loss_history:
                loss_arr = np.array(self.agent.loss_history)
                lx = np.arange(len(loss_arr))
                ax.plot(lx, loss_arr, alpha=0.25, color='#a855f7', linewidth=0.8)
                l_ma, l_x = ma(loss_arr)
                ax.plot(l_x, l_ma, color='#c084fc', linewidth=2, label=f'{window}-Step Ort.')
                ax.set_title('Eğitim Loss Geçmişi (Huber)')
                ax.set_xlabel('Öğrenme Adımı'); ax.set_ylabel('Loss')
                ax.legend(facecolor='#1e2230', labelcolor='#c8d0e0')
                ax.grid(True, alpha=0.2)
            else:
                ax.text(0.5, 0.5, 'Loss verisi yok', transform=ax.transAxes,
                        ha='center', va='center', color='#c8d0e0')

            plt.suptitle(
                'TrafficLightOptimizationDQN — Eğitim Sonuçları',
                color='#8ab4f8', fontsize=14, fontweight='bold')
            plt.tight_layout(rect=[0, 0, 1, 0.96])

            save_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), 'training_results.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight',
                        facecolor=fig.get_facecolor())
            plt.close(fig)
            print(f"✅ Eğitim grafiği kaydedildi: {save_path}")
        except Exception as e:
            print(f"Grafik kaydedilirken hata: {e}")

    def stop_training(self):
        if self.training_thread and self.training_thread.isRunning():
            self.training_thread.stop()
            self.train_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.param_panel.set_enabled(True)
            self.info_panel.set_status("Eğitim durduruldu", "#f87171")
            self.statusBar().showMessage("Eğitim durduruldu.")

    # ── AI Modu ───────────────────────────────────────────────────────────
    def start_ai_play(self):
        if not self.model_trained:
            QMessageBox.warning(self, "Uyarı", "Önce modeli eğitin!")
            return
        self.game_mode = "ai"
        self.env.reset()
        self.update_ui()
        self.ai_btn.setEnabled(False)
        self.train_btn.setEnabled(False)
        self.human_btn.setEnabled(False)
        self.stop_game_btn.setEnabled(True)
        self.info_panel.set_status("🤖 AI modu aktif", "#22d3ee")

        self.ai_timer = QTimer()
        self.ai_timer.setInterval(150)
        self.ai_timer.timeout.connect(self._ai_step)
        self.ai_timer.start()

    def _ai_step(self):
        if self.env.done:
            self.ai_timer.stop()
            stats = self.env.get_stats()
            self.info_panel.update_stats(stats)
            self.info_panel.set_status("✅ AI episode bitti", "#4ade80")
            self.stop_game()
            return

        state  = self.env._get_state()
        action = self.agent.select_action(state, training=False)
        _, _, _, info = self.env.step(action)

        q_vals = self.agent.get_q_values(state)
        self.info_panel.update_q_values(q_vals)
        self.info_panel.update_queues(self.env)
        self.update_ui()

    # ── Manuel Mod ────────────────────────────────────────────────────────
    def start_human_play(self):
        self.game_mode = "human"
        self.env.reset()
        self.update_ui()
        self.ai_btn.setEnabled(False)
        self.train_btn.setEnabled(False)
        self.human_btn.setEnabled(False)
        self.stop_game_btn.setEnabled(True)
        self.info_panel.set_status(
            "🖱️ Manuel: Faz seçmek için 0-3 tuşlarına bas", "#f59e0b")

        self.ai_timer = QTimer()
        self.ai_timer.setInterval(1000)   # Her saniye araç gelişi
        self.ai_timer.timeout.connect(self._human_auto_step)
        self.ai_timer.start()

    def _human_auto_step(self):
        """Manuel modda ortam zamanla ilerler (ajan aksiyonu 'değiştirme')."""
        if self.env.done:
            self.ai_timer.stop()
            self.stop_game()
            return
        # Mevcut fazı koru
        self.env.step(self.env.current_phase)
        self.info_panel.update_queues(self.env)
        self.update_ui()

    def keyPressEvent(self, event):
        """0-3 tuşları ile faz seç (manuel mod)."""
        if self.game_mode != "human" or self.env.done:
            return
        key_map = {
            Qt.Key_0: 0, Qt.Key_1: 1,
            Qt.Key_2: 2, Qt.Key_3: 3,
        }
        action = key_map.get(event.key())
        if action is not None:
            self.env.step(action)
            self.info_panel.update_queues(self.env)
            self.update_ui()

    def stop_game(self):
        if self.ai_timer:
            self.ai_timer.stop()
            self.ai_timer = None
        self.game_mode = None
        self.stop_game_btn.setEnabled(False)
        self.train_btn.setEnabled(True)
        self.ai_btn.setEnabled(self.model_trained)
        self.human_btn.setEnabled(True)
        self.info_panel.set_status("Hazır", "#a3e635")

    # ── Model Kaydet/Yükle ────────────────────────────────────────────────
    def save_model(self):
        if not self.agent:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Modeli Kaydet", "traffic_dqn_model.pth",
            "PyTorch Model (*.pth)")
        if path:
            self.agent.save(path)
            self.info_panel.set_status(f"💾 Kaydedildi: {os.path.basename(path)}", "#4ade80")
            self.statusBar().showMessage(f"Model kaydedildi: {path}")

    def load_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Model Yükle", "",
            "PyTorch Model (*.pth)")
        if path:
            try:
                if not self.agent:
                    self._create_fresh_agent()
                self.agent.load(path)
                self.model_trained = True
                self.ai_btn.setEnabled(True)
                self.save_btn.setEnabled(True)
                self.info_panel.set_status(f"📂 Yüklendi: {os.path.basename(path)}", "#4ade80")
                self.statusBar().showMessage(f"Model yüklendi: {path}")
            except Exception as e:
                QMessageBox.critical(self, "Hata", f"Model yüklenemedi:\n{e}")

    # ── Sıfırla ───────────────────────────────────────────────────────────
    def reset_all(self):
        self.stop_training()
        self.stop_game()
        self.env.reset()
        self._create_fresh_agent()
        self.model_trained = False
        self.ai_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.info_panel.clear_training()
        self.info_panel.set_status("Sıfırlandı", "#a3e635")
        self.update_ui()
        self.statusBar().showMessage("Ortam ve ajan sıfırlandı.")

    # ── UI Güncelle ───────────────────────────────────────────────────────
    def update_ui(self):
        self.intersection.update()
        self.info_panel.update_queues(self.env)
        if self.agent:
            state = self.env._get_state()
            q_vals = self.agent.get_q_values(state)
            self.info_panel.update_q_values(q_vals)


# =====================
# UYGULAMA GİRİŞİ
# =====================
def main():
    app = QApplication(sys.argv)
    app.setApplicationName("TrafficLightOptimizationDQN")
    app.setStyle("Fusion")

    # Global font
    font = QFont("Segoe UI", 9)
    app.setFont(font)

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
