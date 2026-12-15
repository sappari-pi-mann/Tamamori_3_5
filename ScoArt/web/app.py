"""ScoArt Web Application (Stage 4 + Stage 5: Streamlit Integration with Optional AI).

Integrates Stage 1 (image_analysis), Stage 2 (music_parameters),
Stage 3 (music_generation), and Stage 5 (ai_analysis) with safe fallback.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

# Ensure project root is importable when launched via `streamlit run web/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_analysis import get_openai_model, is_api_configured  # noqa: E402
from image_analysis import (  # noqa: E402
    extract_features_from_array,
    visualize_analysis,
)
from music_generation import generate_music  # noqa: E402
from music_parameters import (  # noqa: E402
    DEFAULT_CONFIG,
    STANDARD_EMOTIONS,
    MappingConfig,
    map_features_with_ai_assistance,
    parse_emotion_input,
)

SUPPORTED_FORMATS = ["png", "jpg", "jpeg", "webp", "bmp"]
GENERATED_DIR = PROJECT_ROOT / "assets" / "generated"

SECTION_LABELS_JA = {
    "intro": "導入 (Intro)",
    "development": "展開 (Development)",
    "climax": "盛り上がり (Climax)",
    "outro": "終結 (Outro)",
}


def _load_uploaded_image(uploaded_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into an RGB uint8 array (max dimension 800px)."""
    if not uploaded_bytes:
        raise ValueError("アップロードされたファイルが空です。")

    with Image.open(io.BytesIO(uploaded_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        w, h = img.size
        if w < 8 or h < 8:
            raise ValueError("画像サイズが小さすぎます（幅・高さ8px以上が必要です）。")
        max_size = 800
        if max(w, h) > max_size:
            scale = max_size / float(max(w, h))
            new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
            img = img.resize(new_size, Image.Resampling.LANCZOS)
        return np.asarray(img, dtype=np.uint8)


def _render_color_swatches(dominant_colors: list[dict[str, Any]]) -> None:
    """Render dominant color palette chips in Streamlit."""
    if not dominant_colors:
        return
    cols = st.columns(len(dominant_colors))
    for col, item in zip(cols, dominant_colors):
        hex_code = item["hex"]
        ratio_pct = item["ratio"] * 100.0
        col.markdown(
            f"""
            <div style="text-align:center; padding:4px;">
              <div style="background:{hex_code}; height:44px; border-radius:8px; border:1px solid #ddd;"></div>
              <div style="font-size:0.8rem; margin-top:4px;"><code>{hex_code}</code><br>{ratio_pct:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _run_pipeline(
    image_rgb: np.ndarray,
    file_name: str,
    file_hash: str,
    emotion_weights: dict[str, float],
    free_text: str,
    config: MappingConfig,
    use_ai: bool = True,
) -> dict[str, Any]:
    """Run Stage 1 -> Stage 2 (+ Stage 5 AI) -> Stage 3 and return all results."""
    features = extract_features_from_array(image_rgb)
    features["metadata"]["source_name"] = file_name

    emotion_state = parse_emotion_input(
        emotions=emotion_weights if emotion_weights else None,
        free_text=free_text,
        config=config,
    )
    ai_bundle = map_features_with_ai_assistance(
        image_features=features,
        image_rgb=image_rgb,
        emotions=emotion_state,
        config=config,
        use_ai=use_ai,
    )
    music_params = ai_bundle["final_params"]

    stem = Path(file_name).stem or "artwork"
    safe_stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in stem)[:32]
    basename = f"{safe_stem}_{file_hash[:8]}"

    GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    # Save temporary RGB image for visualize_analysis
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_img:
        tmp_img_path = Path(tmp_img.name)
    try:
        Image.fromarray(image_rgb).save(tmp_img_path)
        vis_path = GENERATED_DIR / f"{basename}_analysis.png"
        visualize_analysis(
            tmp_img_path,
            features=features,
            output_path=vis_path,
            show=False,
        )
        vis_bytes = vis_path.read_bytes()
    finally:
        if tmp_img_path.exists():
            tmp_img_path.unlink()

    gen_result = generate_music(
        music_params=music_params,
        output_dir=GENERATED_DIR,
        basename=basename,
        seed=int(file_hash[:8], 16) % 100000,
    )

    wav_path = Path(gen_result["wav_path"])
    midi_path = Path(gen_result["midi_path"])

    return {
        "file_name": file_name,
        "basename": basename,
        "features": features,
        "emotion_state": emotion_state.to_dict(),
        "music_params": music_params,
        "rule_based_params": ai_bundle["rule_based_params"],
        "ai_assisted_params": ai_bundle["ai_assisted_params"],
        "scene_analysis": ai_bundle["scene_analysis"],
        "emotion_analysis": ai_bundle["emotion_analysis"],
        "comparison_changes": ai_bundle["comparison_changes"],
        "ai_enabled": ai_bundle["ai_enabled"],
        "ai_active": ai_bundle["ai_active"],
        "fallback_notices": ai_bundle["fallback_notices"],
        "generation": {k: v for k, v in gen_result.items() if k != "song_data"},
        "sections": gen_result["sections"],
        "wav_bytes": wav_path.read_bytes(),
        "midi_bytes": midi_path.read_bytes(),
        "vis_bytes": vis_bytes,
    }


def main() -> None:
    st.set_page_config(
        page_title="ScoArt — 絵が音楽になる",
        page_icon="🎨",
        layout="wide",
    )

    # Subtle artistic header styling
    st.markdown(
        """
        <style>
        .scoart-hero {
            padding: 0.6rem 0 1.0rem 0;
            border-bottom: 1px solid rgba(128, 128, 128, 0.2);
            margin-bottom: 1.2rem;
        }
        .scoart-title {
            font-size: 2.1rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            margin-bottom: 0.15rem;
        }
        .scoart-sub {
            font-size: 1.0rem;
            opacity: 0.8;
        }
        </style>
        <div class="scoart-hero">
            <div class="scoart-title">ScoArt — 絵が音楽になる</div>
            <div class="scoart-sub">Turn your art into music. 画像の色彩・形状・構図と、あなたの感情から約1分のオリジナル楽曲を生成します。</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar: AI assistance & experiment/tuning controls
    with st.sidebar:
        st.header("AI補助機能（第5段階）")
        use_ai = st.toggle("OpenAI API によるAI補助を使う", value=True)
        if is_api_configured():
            st.success(f"OpenAI APIキー設定済み（モデル: `{get_openai_model()}`）")
        else:
            st.info(
                "`.env` の `OPENAI_API_KEY` が未設定（または `yourkey`）です。"
                "生成時はルールベース処理へ安全にフォールバックします。"
            )

        st.markdown("---")
        st.header("変換バランス調整（実験用）")
        st.caption("仕様書8-1に基づき、画像と感情の反映比率や基本テンポを調整できます。")
        emotion_weight = st.slider(
            "感情の重み（明暗・ムード面）",
            min_value=0.1,
            max_value=0.9,
            value=float(DEFAULT_CONFIG.emotion_valence_weight),
            step=0.05,
        )
        image_weight = round(1.0 - emotion_weight, 2)
        st.caption(f"画像の重み: {image_weight:.2f} / 感情の重み: {emotion_weight:.2f}")

        base_bpm = st.slider(
            "基準テンポ (Base BPM)",
            min_value=70,
            max_value=240,
            value=int(DEFAULT_CONFIG.base_bpm),
            step=2,
        )
        duration_sec = st.slider(
            "楽曲の長さ（秒）",
            min_value=30,
            max_value=90,
            value=int(DEFAULT_CONFIG.default_duration_sec),
            step=5,
        )

    custom_config = MappingConfig.from_dict(
        {
            "image_valence_weight": image_weight,
            "emotion_valence_weight": emotion_weight,
            "image_arousal_weight": image_weight,
            "emotion_arousal_weight": emotion_weight,
            "base_bpm": float(base_bpm),
            "default_duration_sec": int(duration_sec),
        }
    )

    # Top two-column workspace: Image (Left) & Emotion Input (Right)
    col_img, col_input = st.columns([1.05, 1.0], gap="large")

    image_rgb: np.ndarray | None = None
    uploaded_bytes: bytes | None = None
    file_hash = ""
    file_name = ""

    with col_img:
        st.subheader("1. 画像をアップロード")
        uploaded_file = st.file_uploader(
            "対応形式: PNG / JPG / JPEG / WEBP / BMP",
            type=SUPPORTED_FORMATS,
            help="音楽にしたい絵画やイラスト・写真をアップロードしてください。",
        )

        if uploaded_file is not None:
            try:
                uploaded_bytes = uploaded_file.getvalue()
                file_name = uploaded_file.name
                file_hash = hashlib.sha256(uploaded_bytes).hexdigest()
                image_rgb = _load_uploaded_image(uploaded_bytes)
                st.image(
                    image_rgb,
                    caption=f"{file_name} ({image_rgb.shape[1]} × {image_rgb.shape[0]} px)",
                    use_container_width=True,
                )
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                st.error(f"画像の読み込みに失敗しました。対応している画像ファイルか確認してください。（詳細: {exc}）")
                image_rgb = None
            except Exception as exc:
                st.error(f"予期しない画像処理エラーが発生しました: {exc}")
                image_rgb = None
        else:
            st.info("左上のエリアから画像をアップロードすると、ここにプレビューが表示されます。")

    with col_input:
        st.subheader("2. あなたが感じる気持ちを入力")
        selected_emotions = st.multiselect(
            "当てはまる感情を選択（複数選択可）",
            options=list(STANDARD_EMOTIONS),
            placeholder="例: 懐かしい、嬉しい、寂しい など",
        )

        emotion_weights: dict[str, float] = {}
        if selected_emotions:
            st.caption("各感情の強さ（重み）を調整できます：")
            for em in selected_emotions:
                emotion_weights[em] = st.slider(
                    f"「{em}」の強さ",
                    min_value=0.1,
                    max_value=1.0,
                    value=1.0,
                    step=0.1,
                    key=f"weight_{em}",
                )

        free_text = st.text_area(
            "自由入力（今の気持ちや絵から受ける印象を言葉で）",
            placeholder="例: 夕暮れを見ていて少し切ないけれど、どこか温かい気持ちになる",
            height=96,
        )

        if not selected_emotions and not free_text.strip():
            st.caption("※ 感情を入力しない場合は、画像の特徴のみをベースに音楽を生成します。")

        st.markdown("---")
        generate_clicked = st.button(
            "🎵 音楽を生成する",
            type="primary",
            use_container_width=True,
            disabled=(image_rgb is None),
        )

    if generate_clicked:
        if image_rgb is None:
            st.warning("先に有効な画像をアップロードしてください。")
        else:
            with st.spinner("画像を解析し、感情と統合して楽曲を生成しています..."):
                try:
                    result = _run_pipeline(
                        image_rgb=image_rgb,
                        file_name=file_name,
                        file_hash=file_hash,
                        emotion_weights=emotion_weights,
                        free_text=free_text,
                        config=custom_config,
                        use_ai=use_ai,
                    )
                    st.session_state["scoart_result"] = result
                except Exception as exc:
                    st.error("楽曲の生成中にエラーが発生しました。入力内容や画像形式を確認して再試行してください。")
                    with st.expander("エラー詳細"):
                        st.exception(exc)

    # Display generated music & analysis results
    result = st.session_state.get("scoart_result")
    if result:
        st.markdown("---")
        st.subheader("3. 生成された音楽")

        gen = result["generation"]
        params = result["music_params"]
        summary = params["analysis_summary"]
        emo_state = result["emotion_state"]
        features = result["features"]

        # Audio playback + Download buttons
        play_col, dl_col = st.columns([1.4, 1.0], gap="large")
        with play_col:
            st.audio(result["wav_bytes"], format="audio/wav")
            st.caption(
                f"長さ: 約 {gen['actual_duration_sec']} 秒 ｜ "
                f"BPM: {gen['bpm']} ｜ Key: {gen['key']} ({gen['scale']}) ｜ "
                f"レンダリング方式: `{gen['render_backend']}`"
            )

        with dl_col:
            b1, b2 = st.columns(2)
            b1.download_button(
                label="⬇ WAVをダウンロード",
                data=result["wav_bytes"],
                file_name=f"{result['basename']}.wav",
                mime="audio/wav",
                use_container_width=True,
            )
            b2.download_button(
                label="⬇ MIDIをダウンロード",
                data=result["midi_bytes"],
                file_name=f"{result['basename']}.mid",
                mime="audio/midi",
                use_container_width=True,
            )

        # How Image + Emotion Combined
        st.subheader("4. 画像と感情の統合結果")
        if summary["is_divergent"]:
            st.info(
                "画像の雰囲気とあなたの感情にコントラスト（ズレ）が検出されました。"
                "片方に上書きせず、両方の要素を織り交ぜた表現（コード進行: "
                f"`{params['Chord']['category']}` / 不協和音レベル: `{params['Harmony']['dissonance_level']:.2f}`）に反映しています。"
            )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("画像の明るさ・印象 (Valence)", f"{summary['image_valence']:+.2f}")
        m2.metric(
            "あなたの感情 (Valence)",
            f"{emo_state['valence']:+.2f}" if emo_state["intensity"] > 0 else "未入力",
        )
        m3.metric("統合後のムード (Combined)", f"{summary['combined_valence']:+.2f}")
        m4.metric("画像×感情の乖離度", f"{summary['image_emotion_divergence']:.2f}")

        if emo_state["emotions"]:
            emo_text = " / ".join(f"{k}: {v*100:.0f}%" for k, v in emo_state["emotions"].items())
            st.caption(f"反映された感情比率: {emo_text}")
        if emo_state["detected_from_text"]:
            st.caption(f"自由入力から検出された感情キーワード: {', '.join(emo_state['detected_from_text'])}")

        # AI status banner
        if result.get("ai_active"):
            st.success("🤖 OpenAI API による情景・感情解釈および音楽パラメータ補助を適用しました。")
        elif result.get("ai_enabled"):
            notices = result.get("fallback_notices") or []
            detail = notices[0] if notices else "ルールベース処理へフォールバックしました。"
            st.warning(f"ℹ️ AI補助はフォールバックされました（ルールベースで正常生成）: {detail}")
        else:
            st.caption("現在はルールベースのみ（AI補助 OFF）で生成しています。")

        # Detailed Tabs: Music Parameters | AI Comparison | Image Analysis | Raw JSON
        tab_music, tab_ai, tab_image, tab_json = st.tabs(
            [
                "🎼 音楽パラメータ・楽曲構成",
                "🤖 AI解釈・導入前後の比較",
                "🎨 画像解析結果・可視化",
                "🧾 詳細データ (JSON)",
            ]
        )

        with tab_music:
            c_left, c_right = st.columns(2, gap="large")
            with c_left:
                st.markdown("**基本パラメータ**")
                st.table(
                    {
                        "項目": ["BPM", "Key / Scale", "拍子 / グルーヴ", "コード進行", "ダイナミクス", "アーティキュレーション"],
                        "値": [
                            str(params["BPM"]),
                            f"{params['Key']} / {params['Scale']}",
                            f"{params['Rhythm']['time_signature']} ({params['Rhythm']['groove']})",
                            " → ".join(params["Chord"]["progression"]),
                            f"{params['Dynamics']['base_level']} (velocity {params['Dynamics']['velocity_mean']})",
                            f"{params['Articulation']['style']} (長さ比 {params['Articulation']['note_length_ratio']})",
                        ],
                    }
                )

            with c_right:
                st.markdown("**使用楽器と役割分担**")
                inst = params["Instrument"]
                st.table(
                    {
                        "役割": ["メロディ", "和音 (Harmony)", "ベース", "リズム", "背景 (Pad)"],
                        "担当楽器": [
                            inst["melody"],
                            inst["harmony"],
                            inst["bass"],
                            inst["rhythm"],
                            inst["pad"],
                        ],
                    }
                )

            st.markdown("**楽曲の展開（4部構成）**")
            sec_cols = st.columns(len(result["sections"]))
            for s_col, sec in zip(sec_cols, result["sections"]):
                label = SECTION_LABELS_JA.get(sec["name"], sec["name"])
                bars = sec["end_bar"] - sec["start_bar"]
                s_col.markdown(
                    f"**{label}**  \n"
                    f"小節 {sec['start_bar']+1}〜{sec['end_bar']} ({bars}小節)  \n"
                    f"音量倍率: `{sec['velocity_scale']:.2f}`  \n"
                    f"役割: {', '.join(sec['active_roles'])}"
                )

        with tab_ai:
            scene_res = result.get("scene_analysis")
            emo_res = result.get("emotion_analysis")
            rb = result.get("rule_based_params") or params
            ai_p = result.get("ai_assisted_params") or params

            if not result.get("ai_enabled"):
                st.info("サイドバーで「OpenAI API によるAI補助を使う」を ON にすると、AI解釈と導入前後の比較が表示されます。")
            else:
                ai_c1, ai_c2 = st.columns(2, gap="large")
                with ai_c1:
                    st.markdown("**1. AI シーン・雰囲気解釈**")
                    if scene_res:
                        st.write(f"**情景:** {scene_res.get('scene_summary', '-')}")
                        st.write(f"**雰囲気:** {scene_res.get('atmosphere', '-')}")
                        motifs = scene_res.get("detected_motifs") or []
                        st.write(f"**モチーフ:** {', '.join(motifs) if motifs else '（ルールベース推定）'}")
                        sug_inst = scene_res.get("suggested_instruments") or []
                        st.write(f"**推奨楽器候補:** {', '.join(sug_inst) if sug_inst else '-'}")
                with ai_c2:
                    st.markdown("**2. AI 感情・自由入力の整理**")
                    if emo_res:
                        st.write(f"**整理された感情:** {emo_res.get('emotion_summary', '-')}")
                        st.write(f"**画像と感情の関係:** `{emo_res.get('image_emotion_relationship', '-')}`")
                        org_emos = emo_res.get("organized_emotions") or {}
                        if org_emos:
                            st.write(
                                "**感情配分:** "
                                + " / ".join(f"{k}: {v*100:.0f}%" for k, v in org_emos.items())
                            )

                st.markdown("**3. AI導入前（ルールベースのみ） vs AI導入後（AI補助あり）の比較**")
                st.table(
                    {
                        "パラメータ": [
                            "BPM",
                            "Key / Scale",
                            "コード進行カテゴリ",
                            "メロディ楽器",
                            "ハーモニー楽器",
                            "メロディ輪郭",
                            "不協和音レベル",
                            "アーティキュレーション",
                        ],
                        "AI導入前（ルールベース）": [
                            str(rb["BPM"]),
                            f"{rb['Key']} / {rb['Scale']}",
                            str(rb["Chord"]["category"]),
                            str(rb["Instrument"]["melody"]),
                            str(rb["Instrument"]["harmony"]),
                            str(rb["Melody"]["contour"]),
                            f"{rb['Harmony']['dissonance_level']:.2f}",
                            str(rb["Articulation"]["style"]),
                        ],
                        "AI導入後（AI補助）": [
                            str(ai_p["BPM"]),
                            f"{ai_p['Key']} / {ai_p['Scale']}",
                            str(ai_p["Chord"]["category"]),
                            str(ai_p["Instrument"]["melody"]),
                            str(ai_p["Instrument"]["harmony"]),
                            str(ai_p["Melody"]["contour"]),
                            f"{ai_p['Harmony']['dissonance_level']:.2f}",
                            str(ai_p["Articulation"]["style"]),
                        ],
                    }
                )
                assist_info = ai_p.get("ai_assistance", {})
                if assist_info.get("rationale"):
                    st.info(f"**AI調整の理由:** {assist_info['rationale']}")
                changes = result.get("comparison_changes") or []
                if changes:
                    st.caption("変更された項目: " + "、".join(f"{c['parameter']} ({c['before']} → {c['after']})" for c in changes))
                else:
                    st.caption("変更された項目: なし（ルールベースと同一のパラメータが使用されました）")

        with tab_image:
            st.markdown("**主要カラーパレット**")
            _render_color_swatches(features["color"]["dominant_colors"])

            col_a, col_b, col_c = st.columns(3)
            col_a.metric("平均明度", f"{features['brightness']['mean_brightness']:.2f}")
            col_b.metric("平均彩度", f"{features['brightness']['mean_saturation']:.2f}")
            col_c.metric("輪郭密度", f"{features['edge']['edge_density']:.3f}")

            col_d, col_e, col_f = st.columns(3)
            col_d.metric("直線 / 曲線比", f"{features['shape']['straight_line_ratio']:.2f} / {features['shape']['curve_ratio']:.2f}")
            col_e.metric("空白割合", f"{features['composition']['whitespace_ratio']:.2f}")
            col_f.metric(
                "左右 / 上下バランス",
                f"{features['composition']['left_right_balance']['balance_score']:.2f} / {features['composition']['top_bottom_balance']['balance_score']:.2f}",
            )

            st.markdown("**画像解析6パネル可視化**")
            st.image(result["vis_bytes"], use_container_width=True)

        with tab_json:
            j1, j2 = st.columns(2)
            with j1:
                st.markdown("**音楽パラメータ JSON**")
                st.json(params)
            with j2:
                st.markdown("**画像解析数値データ JSON**")
                st.json(features)

            export_payload = json.dumps(
                {
                    "image_features": features,
                    "music_parameters": params,
                    "generation": gen,
                },
                ensure_ascii=False,
                indent=2,
            )
            st.download_button(
                label="⬇ 解析・パラメータJSONをダウンロード",
                data=export_payload.encode("utf-8"),
                file_name=f"{result['basename']}_data.json",
                mime="application/json",
            )


if __name__ == "__main__":
    main()
