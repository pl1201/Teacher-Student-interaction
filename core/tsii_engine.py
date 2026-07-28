# -*- coding: utf-8 -*-
import math
import numpy as np
from .config import (
    DEFAULT_D_THRESHOLD, DEFAULT_BETA, DEFAULT_ALPHA,
    DEFAULT_K_TAU, DEFAULT_GAMMA_DECAY, DEFAULT_EPSILON_PX,
    EMA_ALPHA, DIRECTION_WINDOW,
    DEFAULT_LAMBDA, DEFAULT_GAMMA, DEFAULT_W
)

class TSIIEngine:
    """
    Bá»™ mÃ¡y tÃ­nh toÃ¡n TSII V3 há»£p nháº¥t.
    Quáº£n lÃ½ toÃ n bá»™ tráº¡ng thÃ¡i tÃ­ch lÅ©y trong má»™t tiáº¿t há»c (hoáº·c video).
    Há»— trá»£ cáº£ cháº¿ Ä‘á»™ xá»­ lÃ½ thá»i gian thá»±c tá»«ng giÃ¢y (Live) vÃ  xá»­ lÃ½ hÃ ng loáº¡t (Batch).
    """
    def __init__(
        self,
        num_students=9,
        d_threshold=DEFAULT_D_THRESHOLD,
        beta=DEFAULT_BETA,
        alpha=DEFAULT_ALPHA,
        k_tau=DEFAULT_K_TAU,
        gamma_decay=DEFAULT_GAMMA_DECAY,
        epsilon_px=DEFAULT_EPSILON_PX,
        direction_window=DIRECTION_WINDOW,
        ema_alpha=EMA_ALPHA,
        lambda_val=DEFAULT_LAMBDA,
        gamma_val=DEFAULT_GAMMA,
        W=DEFAULT_W,
        ablate_distance=False,
        ablate_attention=False,
        ablate_idle=False
    ):
        self.N = num_students
        self.d_threshold = d_threshold
        self.beta = beta
        self.alpha = alpha
        self.k_tau = k_tau
        self.gamma_decay = gamma_decay
        self.epsilon_px = epsilon_px
        self.direction_window = direction_window
        self.ema_alpha = ema_alpha
        self.lambda_val = lambda_val
        self.gamma_val = gamma_val
        self.W = W
        self.ablate_distance = ablate_distance
        self.ablate_attention = ablate_attention
        self.ablate_idle = ablate_idle

        self.reset()

    def reset(self):
        """Khá»Ÿi Ä‘á»™ng láº¡i toÃ n bá»™ tráº¡ng thÃ¡i."""
        self.sec_idx = 0
        
        # Lá»‹ch sá»­ tá»a Ä‘á»™ giÃ¡o viÃªn (lÃ m mÆ°á»£t EMA vÃ  tÃ­nh hÆ°á»›ng di chuyá»ƒn)
        self.teacher_m_history = []
        self.teacher_px_history = []
        self.last_students_m = []
        
        # Lá»‹ch sá»­ biá»ƒu Ä‘á»“ (Timelines)
        self.tsii_timeline = []
        self.distance_timeline = []
        self.attention_timeline = []
        self.timeseries = []
        
        self.ema_tx = None
        self.ema_ty = None
        self.u_t_prev = np.array([0.0, -1.0], dtype=np.float32)
        self.u_px_prev = np.array([0.0, -1.0], dtype=np.float32)
        
        # Grace Period for Live Tracking
        self.last_teacher_m = None
        self.last_teacher_px = None
        self.lost_seconds = 0
        
        # Bá»™ Ä‘áº¿m Ä‘á»©ng yÃªn cá»§a giÃ¡o viÃªn
        self.tau_idle = 0.0
        self.C_tau = 0.0
        
        # Chá»‰ sá»‘ tÃ­ch lÅ©y phi cá»§a tá»«ng há»c sinh
        self.phi_history = [[] for _ in range(self.N)]
        self.total_phi_sum = 0.0
        self.total_interact_count = 0
        
        # Lá»‹ch sá»­ I_i (Proximity Indicator) phá»¥c vá»¥ tÃ­nh trung bÃ¬nh trÆ°á»£t A_i (10s)
        self.I_history = [[] for _ in range(self.N)]
        
        # EMA state cho TSII_live vÃ  2 chá»‰ sá»‘ thÃ nh pháº§n
        # EMA_t = alpha * x_t + (1 - alpha) * EMA_{t-1}
        self.ema_tsii = None   # EMA cá»§a tsii tá»©c thá»i
        self.ema_A = None      # EMA cá»§a I_gÃ³c tá»©c thá»i
        self.ema_B = None      # EMA cá»§a I_khoáº£ng_cÃ¡ch tá»©c thá»i
        
        # Sá»± kiá»‡n vÃ  thá»i gian nÃ¡n láº¡i (Dwell Time & SPE Events)
        self.dwell_timer = [0] * self.N
        self.spe_confirmed = [False] * self.N
        self.spe_duration = [0.0] * self.N
        self.active_session = None
        
        self.spe_events = []
        self.realtime_logs = []
        
        # Live metrics
        self.tsii_history = []
        self.phi_mean_hist = []
        self.tsii_live = 0.0
        self.tsii_cumulative = 0.0
        self.DIVI_live = 0.0
        self.state_str = 'BAO QUÃT'
        self.d_nearest = 999.0
        self.i_star = -1

    def update(self, teacher_m, teacher_px, students_m, students_px, student_active):
        """
        Cáº­p nháº­t tráº¡ng thÃ¡i táº¡i giÃ¢y sec_idx.
        
        Args:
            teacher_m: Tuple/List (x_m, y_m) hoáº·c None náº¿u máº¥t dáº¥u
            teacher_px: Tuple/List (cx_px, cy_px) hoáº·c None
            students_m: Danh sÃ¡ch tá»a Ä‘á»™ mÃ©t cá»§a há»c sinh [[x_m, y_m], ...]
            students_px: Danh sÃ¡ch tá»a Ä‘á»™ pixel cá»§a há»c sinh [[cx_px, cy_px], ...]
            student_active: Máº£ng boolean kÃ­ch thÆ°á»›c N thá»ƒ hiá»‡n tráº¡ng thÃ¡i hoáº¡t Ä‘á»™ng cá»§a há»c sinh
            stgt_attn_matrix: Matrix Attention STGT (heads, N+1, N+1) hoáº·c None
            
        Returns:
            dict: Káº¿t quáº£ tÃ­nh toÃ¡n táº¡i giÃ¢y hiá»‡n táº¡i
        """
        # Má»Ÿ rá»™ng kÃ­ch thÆ°á»›c danh sÃ¡ch náº¿u sá»‘ lÆ°á»£ng há»c sinh thá»±c táº¿ lá»›n hÆ¡n self.N
        N_cur = max(len(students_m), self.N)
        if N_cur > self.N:
            self.phi_history.extend([[] for _ in range(N_cur - self.N)])
            self.I_history.extend([[] for _ in range(N_cur - self.N)])
            self.dwell_timer.extend([0] * (N_cur - self.N))
            self.spe_confirmed.extend([False] * (N_cur - self.N))
            self.spe_duration.extend([0.0] * (N_cur - self.N))
            self.N = N_cur

        # --- 1. LÃ€M MÆ¯á»¢T EMA Tá»ŒA Äá»˜ GIÃO VIÃŠN & GRACE PERIOD ---
        if teacher_m is not None and teacher_m[0] != -999.0:
            tx_raw, ty_raw = teacher_m
            self.last_teacher_m = teacher_m
            self.last_teacher_px = teacher_px
            self.lost_seconds = 0
        else:
            self.lost_seconds += 1
            # Grace Period: 30 giÃ¢y (TÄƒng lÃªn Ä‘á»ƒ chá»‘ng sá»¥t Ä‘iá»ƒm quÃ¡ nhanh do YOLO máº¥t box)
            if self.lost_seconds <= 30 and self.last_teacher_m is not None:
                tx_raw, ty_raw = self.last_teacher_m
                teacher_m = self.last_teacher_m
                teacher_px = self.last_teacher_px
            else:
                tx_raw, ty_raw = None, None

        if tx_raw is not None:
            if self.ema_tx is None:
                self.ema_tx, self.ema_ty = tx_raw, ty_raw
            else:
                self.ema_tx = self.ema_alpha * tx_raw + (1.0 - self.ema_alpha) * self.ema_tx
                self.ema_ty = self.ema_alpha * ty_raw + (1.0 - self.ema_alpha) * self.ema_ty
            tx_m, ty_m = self.ema_tx, self.ema_ty
            self.teacher_m_history.append((tx_m, ty_m))
        else:
            tx_m, ty_m = None, None
            self.ema_tx, self.ema_ty = None, None
            self.teacher_m_history.append((-999.0, -999.0))

        if teacher_px is not None:
            self.teacher_px_history.append((float(teacher_px[0]), float(teacher_px[1])))
        else:
            self.teacher_px_history.append(None)

        # --- 2. TÃNH VECTOR HÆ¯á»šNG DI CHUYá»‚N UT (MÃ‰T & PIXEL) ---
        # TÃ­nh trÃªn khÃ´ng gian mÃ©t
        # u_t (hat_v_gv) vÃ  v_gv
        v_gv = np.array([0.0, 0.0], dtype=np.float32)
        if tx_m is not None and len(self.teacher_m_history) > 1:
            # TÃ¬m tá»a Ä‘á»™ há»£p lá»‡ gáº§n nháº¥t trÆ°á»›c Ä‘Ã³
            tx_m_prev, ty_m_prev = None, None
            for idx in range(len(self.teacher_m_history) - 2, -1, -1):
                val = self.teacher_m_history[idx]
                if val[0] != -999.0:
                    # Force cache bust
                    t_x, t_y = val[0], val[1]
                    tx_m_prev, ty_m_prev = t_x, t_y
                    break
            if tx_m_prev is not None:
                v_gv = np.array([tx_m - tx_m_prev, ty_m - ty_m_prev], dtype=np.float32)
                
        # TÃ­nh trÃªn khÃ´ng gian pixel Ä‘á»ƒ phÃ¡t hiá»‡n Ä‘á»©ng yÃªn
        u_px = self.u_px_prev.copy()
        is_stationary = True
        if teacher_px is not None:
            tx_px, ty_px = float(teacher_px[0]), float(teacher_px[1])
            prev_px_idx = max(0, len(self.teacher_px_history) - 1 - self.direction_window)
            tx_px_prev, ty_px_prev = None, None
            for lookup_idx in range(prev_px_idx, -1, -1):
                if self.teacher_px_history[lookup_idx] is not None:
                    tx_px_prev, ty_px_prev = self.teacher_px_history[lookup_idx]
                    break
            
            if tx_px_prev is not None and len(self.teacher_px_history) > 1:
                raw_px = np.array([tx_px - tx_px_prev, ty_px - ty_px_prev], dtype=np.float32)
                raw_px_norm = np.linalg.norm(raw_px)
                if raw_px_norm > self.epsilon_px:
                    u_px = raw_px
                    is_stationary = False
                else:
                    is_stationary = True

        self.u_px_prev = u_px.copy()
        
        # Cáº­p nháº­t hÆ°á»›ng chÃº Ã½ mÃ©t u_t (hat_v_gv)
        u_t = self.u_t_prev.copy()
        if not is_stationary:
            # LÃ m mÆ°á»£t báº±ng EMA khi di chuyá»ƒn
            u_t = self.ema_alpha * v_gv + (1.0 - self.ema_alpha) * self.u_t_prev
            
        self.u_t_prev = u_t.copy()
        norm_u = np.linalg.norm(u_t)

        # --- 3. Cáº¬P NHáº¬T THá»œI GIAN Äá»¨NG YÃŠN LIÃŠN Tá»¤C S_T & HÃŒNH PHáº T A ---
        if tx_m is not None:
            if is_stationary:
                self.tau_idle += 1.0  # tau_idle Ä‘Ã³ng vai trÃ² lÃ  s(t) trong LaTeX
            else:
                self.tau_idle = 0.0   # reset hoÃ n toÃ n khi di chuyá»ƒn
                
            n_t = math.floor(self.tau_idle / self.W)
            self.C_tau = 1.0 - math.exp(-self.lambda_val * n_t)  # C_tau Ä‘Ã³ng vai trÃ² A_hoáº¡t Ä‘á»™ng
            if self.ablate_idle:
                self.C_tau = 0.0
        else:
            self.tau_idle = 0.0
            self.C_tau = 0.0

        # --- 4. TÃNH PHI CHO Tá»ªNG Há»ŒC SINH ---
        phi_t = []
        distances_t = []
        angles_t = []
        I_A_t = []
        I_B_t = []
        sum_A_all = 0.0
        sum_B_all = 0.0

        for i in range(self.N):
            if tx_m is None or i >= len(student_active) or not student_active[i]:
                d_ti = float('inf')
                angle_deg = 90.0
                I_i = 0.0
                B_i = 0.0
                phi_ti = 0.0
            else:
                sx_m, sy_m = students_m[i]
                d_ti = math.sqrt((tx_m - sx_m)**2 + (ty_m - sy_m)**2)
                
                # --- TÃ­nh gÃ³c Î¸_i theo cÃ´ng thá»©c bÃ i bÃ¡o TSII V3 ---
                # Î¸_i = arccos(Î”Y_i / d_i) Ã— (180/Ï€)
                # Há»‡ tá»a Ä‘á»™ áº£nh: trá»¥c +Y hÆ°á»›ng xuá»‘ng dÆ°á»›i (chiá»u nhÃ¬n cá»§a GV tá»« bá»¥c giáº£ng)
                # Î”Y_i > 0: SV á»Ÿ phÃ­a trÆ°á»›c GV (trong táº§m nhÃ¬n); < 0: sau lÆ°ng GV
                delta_y = sy_m - ty_m
                # Clamp trÃ¡nh lá»—i domain cá»§a arccos do sai sá»‘ dáº¥u pháº©y Ä‘á»™ng
                cos_val = max(-1.0, min(1.0, delta_y / max(d_ti, 1e-6)))
                angle_deg = math.degrees(math.acos(cos_val))
                
                # --- HÃ m phÃ¢n nhÃ¡nh suy giáº£m báº­c hai I_gÃ³c(i) ---
                if angle_deg <= 135.0:
                    I_i = 1.0 - (angle_deg / 135.0) ** 2
                else:
                    I_i = 0.0   # VÃ¹ng sau lÆ°ng
                if self.ablate_attention:
                    I_i = 0.0
                
                # B_i: Distance Score suy giáº£m theo khoáº£ng cÃ¡ch
                B_i = math.exp(-self.beta * d_ti)
                if self.ablate_distance:
                    B_i = 0.0
                
                # Äiá»ƒm phi cho tá»«ng há»c sinh theo cÃ´ng thá»©c phá»‘i há»£p
                phi_raw = (I_i + B_i) / 2.0 - self.C_tau
                phi_ti = max(0.0, min(1.0, (phi_raw + 1.0) / 2.0))

            distances_t.append(d_ti)
            angles_t.append(angle_deg)
            I_A_t.append(I_i)
            I_B_t.append(B_i)
            phi_t.append(phi_ti)
            sum_A_all += I_i
            if tx_m is not None:
                sum_B_all += B_i

        # --- 5. Cáº¬P NHáº¬T CHá»ˆ Sá» TÆ¯Æ NG TÃC TÃCH LÅ¨Y ---
        # TÃ­nh trung bÃ¬nh cÃ¡c Ä‘iá»ƒm cá»§a nhá»¯ng há»c sinh há»£p lá»‡
        active_count = sum(1 for a in student_active if a)
        effective_N = float(max(1, active_count))
        tsii_raw = -1.0

        if tx_m is not None and active_count > 0:
            # Äiá»ƒm tá»•ng há»£p TSII(t)
            tsii_raw = (sum_A_all + sum_B_all) / (2.0 * effective_N) - self.C_tau
            self.tsii_score = max(0.0, min(1.0, (tsii_raw + 1.0) / 2.0))
        else:
            self.tsii_score = 0.0
            
        d_nearest = float('inf')
        i_star = -1
        
        for i in range(self.N):
            if i < len(student_active) and student_active[i]:
                d = distances_t[i]
                if d < d_nearest:
                    d_nearest = d
                    i_star = i

        # Hysteresis chá»‘ng cháº­p chá»n
        if self.active_session is not None:
            curr_stud = self.active_session["student_idx"]
            if curr_stud < len(student_active) and student_active[curr_stud] and distances_t[curr_stud] <= self.d_threshold + 0.3:
                much_closer_found = False
                for i in range(self.N):
                    if i < len(student_active) and student_active[i] and i != curr_stud:
                        if distances_t[curr_stud] - distances_t[i] > 0.8:
                            much_closer_found = True
                            break
                if not much_closer_found:
                    i_star = curr_stud
                    d_nearest = distances_t[curr_stud]

        # Tráº¡ng thÃ¡i tiáº¿p cáº­n
        state = 'BAO QUÃT'
        if d_nearest <= self.d_threshold:
            state = 'TIáº¾P Cáº¬N'
            
        self.state_str = state
        self.d_nearest = d_nearest
        self.i_star = i_star

        # Cáº­p nháº­t thá»i gian nÃ¡n láº¡i (Dwell Time) & SPE Events
        if tx_m is not None:
            for i in range(self.N):
                if i < len(student_active) and student_active[i] and distances_t[i] <= self.d_threshold:
                    self.total_phi_sum += phi_t[i]
                    self.phi_history[i].append(phi_t[i])
                    self.total_interact_count += 1
                    
                    self.spe_duration[i] += 1.0
                    self.dwell_timer[i] += 1
                    
                    t_dwell = self.dwell_timer[i]
                    if t_dwell == 5:
                        self.spe_confirmed[i] = True
                        self.realtime_logs.append(
                            f"<span class='log-time'>[GiÃ¢y {self.sec_idx:03d}s]</span> "
                            f"<span class='log-spe'>ðŸŒŸ [XÃC NHáº¬N SPE]</span> TÆ°Æ¡ng tÃ¡c Ä‘á»§ 5s vá»›i Há»c sinh {i+1}!"
                        )
                    elif t_dwell == 31:
                        self.realtime_logs.append(
                            f"<span class='log-time'>[GiÃ¢y {self.sec_idx:03d}s]</span> "
                            f"<span class='log-warn'>âš ï¸ [OVER-DWELL]</span> GiÃ¡o viÃªn á»Ÿ quÃ¡ lÃ¢u táº¡i Há»c sinh {i+1} (vÆ°á»£t 30s)."
                        )
                else:
                    # Rá»i tÆ°Æ¡ng tÃ¡c
                    if self.dwell_timer[i] >= 5:
                        dur_ev = self.dwell_timer[i]
                        self.spe_events.append({
                            "student": i,
                            "start": self.sec_idx - dur_ev,
                            "end": self.sec_idx - 1,
                            "duration": dur_ev,
                            "status": "BÃ¬nh thÆ°á»ng" if dur_ev <= 30 else "Pháº¡t Over-dwell"
                        })
                        self.realtime_logs.append(
                            f"<span class='log-time'>[GiÃ¢y {self.sec_idx:03d}s]</span> "
                            f"<span class='log-info'>ðŸŒ [Rá»œI TIáº¾P Cáº¬N]</span> Káº¿t thÃºc SPE vá»›i HS {i+1} sau {dur_ev}s."
                        )
                    self.dwell_timer[i] = 0

        # --- 6. TINH CHI SO TSII ---
        tsii_t = self.tsii_score if active_count > 0 else 0.0
        self.tsii_history.append(tsii_t)
        
        # TÃ­ch lÅ©y DIVI (Äá»™ lá»‡ch chuáº©n cá»§a chá»‰ sá»‘ TSII lá»‹ch sá»­)
        self.DIVI_live = float(np.std(self.tsii_history)) if len(self.tsii_history) >= 2 else 0.0
        
        # TSII Cumulative (TÃ­ch lÅ©y tÃ­nh Ä‘áº¿n thá»i Ä‘iá»ƒm hiá»‡n táº¡i: trung bÃ¬nh cá»™ng cá»§a TSII(t))
        self.tsii_cumulative = float(np.mean(self.tsii_history)) if self.tsii_history else 0.0
        
        # --- 8. EMA LÃ€M MÆ¯á»¢T CHá»ˆ Sá» TSII VÃ€ CÃC THÃ€NH PHáº¦N ---
        # EMA_t = alpha * x_t + (1 - alpha) * EMA_{t-1}
        # alpha = 2 / (30 + 1) â‰ˆ 0.0645: TÆ°Æ¡ng Ä‘Æ°Æ¡ng Moving Average chu ká»³ 30 giÃ¢y
        alpha_ema = self.ema_alpha  # máº·c Ä‘á»‹nh 0.3 tá»« config
        _a = 0.0645  # Há»‡ sá»‘ EMA cho TSII (LÃ m mÆ°á»£t theo Ä‘Ãºng 30 giÃ¢y)
        
        avg_A_now = sum_A_all / effective_N if active_count > 0 else 0.0  # I_gÃ³c tá»©c thá»i
        avg_B_now = sum_B_all / effective_N if active_count > 0 else 0.0  # I_khoáº£ng_cÃ¡ch tá»©c thá»i
        
        # Khá»Ÿi táº¡o EMA táº¡i giÃ¢y Ä‘áº§u tiÃªn báº±ng giÃ¡ trá»‹ tá»©c thá»i
        if self.ema_tsii is None:
            self.ema_tsii = tsii_t
            self.ema_A = avg_A_now
            self.ema_B = avg_B_now
        else:
            self.ema_tsii = _a * tsii_t    + (1.0 - _a) * self.ema_tsii
            self.ema_A   = _a * avg_A_now + (1.0 - _a) * self.ema_A
            self.ema_B   = _a * avg_B_now + (1.0 - _a) * self.ema_B
        
        self.tsii_live = self.ema_tsii
        avg_A_30s = self.ema_A  # giá»¯ tÃªn biáº¿n cÅ© Ä‘á»ƒ khÃ´ng vá»¡ API return
        avg_B_30s = self.ema_B

        # LÆ°u timeline
        self.tsii_timeline.append(round(self.tsii_live, 4))
        self.distance_timeline.append(round(avg_B_30s, 4))
        self.attention_timeline.append(round(avg_A_30s, 4))

        # Cáº­p nháº­t pháº§n tá»­ cuá»‘i cÃ¹ng cá»§a teacher_m_history Ä‘á»ƒ thÃªm phi_t (trá»ng sá»‘ tÆ°Æ¡ng tÃ¡c)
        if self.teacher_m_history and self.teacher_m_history[-1][0] != -999.0:
            last_idx = len(self.teacher_m_history) - 1
            self.teacher_m_history[last_idx] = (
                self.teacher_m_history[last_idx][0], 
                self.teacher_m_history[last_idx][1], 
                self.tsii_live
            )

        # Cáº­p nháº­t tá»a Ä‘á»™ há»c sinh cuá»‘i cÃ¹ng (loáº¡i bá» None)
        self.last_students_m = [s for s in students_m if s is not None]

        # LÆ°u index
        current_sec = self.sec_idx
        idle_n = math.floor(self.tau_idle / self.W) if self.W > 0 else 0
        self.timeseries.append({
            "timestamp_sec": current_sec,
            "student_count": len([s for s in students_m if s is not None]),
            "teacher_x": float(tx_m) if tx_m is not None else None,
            "teacher_y": float(ty_m) if ty_m is not None else None,
            "distance_index": float(avg_B_now),
            "attention_index": float(avg_A_now),
            "idle_seconds": int(self.tau_idle),
            "idle_n": int(idle_n),
            "idle_penalty": float(self.C_tau),
            "tsii_raw": float(tsii_raw),
            "tsii_score": float(tsii_t),
            "tsii_ema": float(self.tsii_live),
            "d_nearest": float(d_nearest) if d_nearest != float('inf') else None,
        })
        self.sec_idx += 1

        return {
            "sec_idx": current_sec,
            "phi_t": phi_t,
            "distances_t": distances_t,
            "angles_t": angles_t,
            "I_A_t": I_A_t,
            "I_B_t": I_B_t,
            "tsii_instant": tsii_t,
            "tsii_live": self.tsii_live,
            "tsii_cumulative": self.tsii_cumulative,
            "DIVI_live": self.DIVI_live,
            "C_tau": self.C_tau,
            "tau_idle": self.tau_idle,
            "idle_n": idle_n,
            "tsii_raw": tsii_raw,
            "d_nearest": self.d_nearest,
            "i_star": self.i_star,
            # "state_str": self.state_str,  # Táº¡m thá»i khÃ´ng Ä‘Æ°a lÃªn hiá»ƒn thá»‹
            # GiÃ¡ trá»‹ tá»©c thá»i (instantaneous) táº¡i giÃ¢y t
            "avg_A": avg_A_now,           # I_chÃº_Ã½(t) tá»©c thá»i
            "avg_B": avg_B_now,           # I_khoáº£ng_cÃ¡ch(t) tá»©c thá»i
            # 30s moving average â€” nháº¥t quÃ¡n vá»›i TSII_30s (dÃ¹ng cho chart hiá»ƒn thá»‹)
            "avg_A_30s": avg_A_30s,       # I_chÃº_Ã½ trung bÃ¬nh 30 giÃ¢y
            "avg_B_30s": avg_B_30s,       # I_khoáº£ng_cÃ¡ch trung bÃ¬nh 30 giÃ¢y
            "realtime_logs": list(self.realtime_logs)
        }

    def finish_session(self):
        """Káº¿t thÃºc tiáº¿t há»c: Ghi nháº­n cÃ¡c event SPE cÃ²n Ä‘ang dá»Ÿ dang."""
        for i in range(self.N):
            if self.dwell_timer[i] >= 10:
                dur_ev = self.dwell_timer[i]
                self.spe_events.append({
                    "student": i,
                    "start": self.sec_idx - dur_ev,
                    "end": self.sec_idx - 1,
                    "duration": dur_ev,
                    "status": "BÃ¬nh thÆ°á»ng" if dur_ev <= 30 else "Pháº¡t Over-dwell"
                })
                
        # 1. % Thá»i gian tÆ°Æ¡ng tÃ¡c
        # 2. Má»©c Ä‘á»™ phÃ¢n bá»• tÆ°Æ¡ng tÃ¡c (Há»‡ sá»‘ CV = std/mean)
        count_per_student = [0] * self.N
        for e in self.spe_events:
            if 0 <= e['student'] < self.N:
                count_per_student[e['student']] += 1
                
        mean_interactions = float(np.mean(count_per_student))
        std_interactions = float(np.std(count_per_student))
        distribution_cv = (std_interactions / mean_interactions) if mean_interactions > 0 else 0.0
        
        return {
            "total_seconds": self.sec_idx,
            "tsii_final": self.tsii_cumulative,
            "spe_events": self.spe_events,
            "distribution_cv": round(distribution_cv, 4),
            "student_dwell_times": [round(d, 1) for d in self.spe_duration],
            "tsii_timeline": self.tsii_timeline,
            "distance_timeline": self.distance_timeline,
            "attention_timeline": self.attention_timeline,
            "timeseries": self.timeseries,
            "realtime_logs": self.realtime_logs
        }
