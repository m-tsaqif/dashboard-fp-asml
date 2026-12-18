"""Interactive spotlight guided tour highlighting live dashboard feature boxes step by step."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st


@dataclass(frozen=True)
class TourStep:
    target_key: str
    title: str
    description: str
    tip: str


ARENA_TOUR_STEPS: list[TourStep] = [
    TourStep(
        target_key="tour_hero_actions",
        title="Tombol aksi cepat & skenario demo",
        description=(
            "Gunakan panel ini untuk memulai permainan baru, langsung melompat ke posisi tajam "
            "**Sisilia (ply 16)** yang penuh tekanan taktis, atau mensimulasikan **Zeitnot (<10 detik)** "
            "untuk melihat lonjakan prediksi risiko *blunder* secara instan."
        ),
        tip="Coba klik 'Muat Sisilia (ply 16)' lalu 'Uji Zeitnot (<10 dtk)' setelah panduan selesai!",
    ),
    TourStep(
        target_key="tour_match_setup",
        title="Pengaturan pertandingan & modulasi SoftElo",
        description=(
            "Pilih mode **vs AI** atau **Pass & Play**, kontrol waktu Blitz (**180+2** atau **180+0**), "
            "sisi bidak, serta slider **Player Elo**. Perubahan Elo langsung memodulasi lapisan "
            "**SoftElo-AdaLN** pada model PsychGraph tanpa perlu mengganti bobot model."
        ),
        tip="Geser slider Player Elo dari 1000 ke 2200 untuk melihat bagaimana pola risiko berubah.",
    ),
    TourStep(
        target_key="tour_board_panel",
        title="Papan catur interaktif & jam Blitz realtime",
        description=(
            "Mainkan langkah dengan **drag-and-drop** atau **klik petak asal lalu petak tujuan** "
            "(tersedia juga dropdown notasi di bawah papan). Di sebelah kiri ada *eval bar*, di atas/bawah "
            "terdapat jam Blitz *realtime*, dan *toggle* **Overlay Fragility** menyorot bidak rapuh yang sedang diserang."
        ),
        tip="Bidak dengan bingkai oranye menandakan kontributor utama skor Graph Fragility F.",
    ),
    TourStep(
        target_key="tour_risk_radar",
        title="Radar risiko blunder realtime (PsychGraph v2.1)",
        description=(
            "Sebelum setiap langkah dimainkan, model **PsychGraph v2.1** terlatih menghitung probabilitas "
            "*blunder* (penurunan peluang menang ≥ 15%), estimasi **Win-Probability Loss (WPLoss)**, "
            "serta kanal fitur yang paling dominan memicu risiko saat ini."
        ),
        tip="Bandingkan angka probabilitas dengan prior populasi Lichess sebesar 10,4%.",
    ),
    TourStep(
        target_key="tour_three_triggers",
        title="Monitor tiga pemicu dinamis blunder",
        description=(
            "Tiga kartu ini melacak tiga pemicu empiris utama sepanjang partai: "
            "**Tekanan waktu (Zeitnot)** dari sisa jam, **Jejak Tilt** dari besar kesalahan langkah sebelumnya, "
            "serta **Piece Tension & Fragility** dari graf interaksi bidak tanpa bantuan engine."
        ),
        tip="Risiko paling tinggi muncul saat sisa waktu <10 detik bertemu efek Tilt atau papan rapuh.",
    ),
    TourStep(
        target_key="tour_telemetry_panel",
        title="Inspektor telemetri, atensi 14×14 & halaman analitik lain",
        description=(
            "Beralih antara grafik **Risk Timeline**, peta **Atensi 14×14** langsung dari blok encoder terakhir "
            "PsychGraph, dan **Log Langkah** lengkap dengan unduhan **PGN**. Jangan lupa jelajahi menu navigasi atas "
            "untuk membuka **Benchmark Model**, **Ablation & XAI Lab**, dan **Simulator What-If**."
        ),
        tip="Anda dapat mengulang panduan ini kapan saja melalui tombol 'Ulangi panduan fitur' di sidebar.",
    ),
]


def init_tour_state() -> None:
    """Enable the spotlight guided tour automatically on a user's first visit."""
    if "tour_active" not in st.session_state:
        st.session_state.tour_active = True
    if "tour_step" not in st.session_state:
        st.session_state.tour_step = 0


def start_tour() -> None:
    st.session_state.tour_active = True
    st.session_state.tour_step = 0


def _next_step() -> None:
    cur = int(st.session_state.get("tour_step", 0))
    if cur + 1 < len(ARENA_TOUR_STEPS):
        st.session_state.tour_step = cur + 1
    else:
        st.session_state.tour_active = False
        st.session_state.tour_step = 0


def _prev_step() -> None:
    cur = int(st.session_state.get("tour_step", 0))
    st.session_state.tour_step = max(0, cur - 1)


def _skip_tour() -> None:
    st.session_state.tour_active = False


def get_active_tour_target() -> tuple[str | None, int, int]:
    """Return (active_target_key, 1-based step_num, total_steps) when tour is running."""
    if not st.session_state.get("tour_active", False):
        return None, 0, len(ARENA_TOUR_STEPS)
    idx = max(0, min(len(ARENA_TOUR_STEPS) - 1, int(st.session_state.get("tour_step", 0))))
    return ARENA_TOUR_STEPS[idx].target_key, idx + 1, len(ARENA_TOUR_STEPS)


def inject_tour_spotlight_css() -> None:
    """Inject spotlight pulse highlight on the active feature box and dim inactive boxes."""
    if not st.session_state.get("tour_active", False):
        return

    idx = max(0, min(len(ARENA_TOUR_STEPS) - 1, int(st.session_state.get("tour_step", 0))))
    step = ARENA_TOUR_STEPS[idx]

    dim_selectors = ", ".join(
        f".st-key-{s.target_key}" for s in ARENA_TOUR_STEPS if s.target_key != step.target_key
    )
    active_sel = f".st-key-{step.target_key}"

    st.html(
        f"""
        <style>
        @keyframes pg-tour-pulse {{
            0%, 100% {{
                box-shadow: 0 0 0 3px #2563EB, 0 0 0 9px rgba(37, 99, 235, 0.22), 0 16px 36px rgba(15, 30, 58, 0.16);
            }}
            50% {{
                box-shadow: 0 0 0 3px #1D4ED8, 0 0 0 14px rgba(37, 99, 235, 0.10), 0 18px 42px rgba(15, 30, 58, 0.20);
            }}
        }}
        .st-key-tour_controller {{
            background: linear-gradient(135deg, rgba(29, 78, 216, 0.09) 0%, rgba(2, 132, 199, 0.05) 100%);
            border: 2px solid #2563EB !important;
            box-shadow: 0 12px 28px rgba(29, 78, 216, 0.14);
            position: relative;
            z-index: 8;
        }}
        {active_sel} {{
            position: relative;
            z-index: 6;
            outline: 3px solid #2563EB;
            outline-offset: 4px;
            border-radius: 14px;
            animation: pg-tour-pulse 2.2s infinite ease-in-out;
            transition: opacity 0.25s ease, filter 0.25s ease, box-shadow 0.25s ease;
        }}
        {dim_selectors} {{
            opacity: 0.40;
            filter: saturate(0.72);
            transition: opacity 0.25s ease, filter 0.25s ease;
        }}
        </style>
        """
    )


def render_tour_callout(target_key: str) -> None:
    """Render the interactive tour popover directly above the active highlighted box."""
    if not st.session_state.get("tour_active", False):
        return

    idx = max(0, min(len(ARENA_TOUR_STEPS) - 1, int(st.session_state.get("tour_step", 0))))
    step = ARENA_TOUR_STEPS[idx]
    if step.target_key != target_key:
        return

    total = len(ARENA_TOUR_STEPS)
    is_last = idx == total - 1

    with st.container(border=True, key="tour_controller"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(
                f":blue-badge[:material/auto_awesome: Panduan fitur · Langkah {idx + 1}/{total}] "
                ":blue-badge[:material/south: Disorot di bawah]"
            )
            with st.container(horizontal=True, horizontal_alignment="right", width="content"):
                st.button(
                    "Lewati",
                    type="tertiary",
                    icon=":material/close:",
                    key="btn_tour_skip",
                    on_click=_skip_tour,
                )

        st.markdown(f"#### {step.title}")
        st.markdown(step.description)
        st.caption(f":material/lightbulb: {step.tip}")
        st.progress((idx + 1) / total)

        with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="right"):
            st.button(
                "Sebelumnya",
                icon=":material/arrow_back:",
                key="btn_tour_prev",
                on_click=_prev_step,
                disabled=(idx == 0),
            )
            st.button(
                "Selesai" if is_last else "Lanjut",
                type="primary",
                icon=":material/check_circle:" if is_last else ":material/arrow_forward:",
                key="btn_tour_next",
                on_click=_next_step,
            )

    # Smoothly scroll tour popover + highlighted feature box into view together
    if idx > 0:
        st.html(
            """
            <script>
            (function() {
              const card = document.querySelector(".st-key-tour_controller");
              if (card) {
                setTimeout(() => card.scrollIntoView({ behavior: "smooth", block: "start" }), 120);
              }
            })();
            </script>
            """,
            unsafe_allow_javascript=True,
        )
