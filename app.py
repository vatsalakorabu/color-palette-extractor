import os
import streamlit as st

from image_processing import load_image_from_upload, extract_image_palette
from video_processing import (
    save_uploaded_video_temp,
    extract_video_palette,
    create_color_timeline,
)
from palette_utils import (
    rgb_to_hex,
    create_palette_bar,
    generate_palette_png_bytes,
    generate_palette_csv,
)

# Page configuration
st.set_page_config(
    page_title="Color Palette Extractor",
    page_icon="🎨",
    layout="wide",
)

st.title("🎨 Color Palette Extraction from Images & Videos")
st.write(
    "Upload an image or video to extract its most dominant colors using **K-Means Clustering**, "
    "complete with HEX/RGB values, color percentages, and downloadable palettes."
)


def display_color_swatches(colors, percentages):
    """Render attractive color swatch cards with HEX, RGB, and percentage."""
    cols = st.columns(len(colors))
    for col, color, pct in zip(cols, colors, percentages):
        hex_code = rgb_to_hex(color)
        r, g, b = color
        with col:
            st.markdown(
                f"""
                <div style="
                    background-color: {hex_code};
                    height: 100px;
                    border-radius: 10px;
                    border: 1px solid #ddd;
                    margin-bottom: 8px;
                "></div>
                <div style="text-align: center; font-family: monospace; font-size: 13px;">
                    <strong>{hex_code}</strong><br/>
                    RGB({r}, {g}, {b})<br/>
                    <span style="color: #666;">{pct:.1f}%</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


# Two main sections as tabs
tab_image, tab_video = st.tabs(["🖼️ Image Processing", "🎬 Video Processing"])

# ==========================================
# TAB 1: IMAGE COLOR PALETTE EXTRACTION
# ==========================================
with tab_image:
    st.subheader("Extract Dominant Colors from an Image")

    col_upload, col_settings = st.columns([2, 1])
    with col_upload:
        uploaded_image = st.file_uploader(
            "Upload an image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            key="image_uploader",
        )
    with col_settings:
        num_img_colors = st.slider(
            "Number of dominant colors",
            min_value=5,
            max_value=8,
            value=5,
            key="img_k_slider",
        )

    if uploaded_image is not None:
        try:
            image_rgb = load_image_from_upload(uploaded_image)

            st.image(image_rgb, caption="Uploaded Image", use_container_width=True)

            with st.spinner("Extracting dominant colors using K-Means..."):
                colors, percentages = extract_image_palette(
                    image_rgb, num_colors=num_img_colors
                )

            st.success("Color palette extracted successfully!")

            # Proportional color bar
            st.markdown("#### Dominant Color Distribution")
            palette_bar = create_palette_bar(colors, percentages)
            st.image(palette_bar, use_container_width=True)

            # Swatches with HEX, RGB, Percentage
            st.markdown("#### Color Swatches & Values")
            display_color_swatches(colors, percentages)

            # Download buttons
            st.markdown("#### Download Results")
            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                png_bytes = generate_palette_png_bytes(
                    colors, percentages, title=f"Palette: {uploaded_image.name}"
                )
                st.download_button(
                    label="⬇️ Download Palette (PNG)",
                    data=png_bytes,
                    file_name="image_color_palette.png",
                    mime="image/png",
                )
            with dl_col2:
                csv_data = generate_palette_csv(colors, percentages)
                st.download_button(
                    label="⬇️ Download Color Data (CSV)",
                    data=csv_data,
                    file_name="image_color_palette.csv",
                    mime="text/csv",
                )

        except Exception as e:
            st.error(f"Error processing image: {e}")

# ==========================================
# TAB 2: VIDEO COLOR PALETTE EXTRACTION
# ==========================================
with tab_video:
    st.subheader("Extract Dominant Colors from a Video")

    v_col1, v_col2, v_col3 = st.columns([2, 1, 1])
    with v_col1:
        uploaded_video = st.file_uploader(
            "Upload a video (MP4, AVI, MOV)",
            type=["mp4", "avi", "mov"],
            key="video_uploader",
        )
    with v_col2:
        num_vid_colors = st.slider(
            "Number of dominant colors",
            min_value=5,
            max_value=8,
            value=5,
            key="vid_k_slider",
        )
    with v_col3:
        interval_sec = st.slider(
            "Frame interval (seconds)",
            min_value=0.5,
            max_value=5.0,
            value=2.0,
            step=0.5,
            key="vid_interval_slider",
        )

    if uploaded_video is not None:
        st.video(uploaded_video)

        if st.button("🚀 Analyze Video Colors", type="primary"):
            temp_video_path = None
            try:
                # Reset stream pointer before saving to temp file
                uploaded_video.seek(0)
                temp_video_path = save_uploaded_video_temp(uploaded_video)

                progress_bar = st.progress(0.0, text="Sampling frames and running K-Means...")

                def update_progress(pct):
                    progress_bar.progress(
                        min(pct, 1.0),
                        text=f"Processing video frames... {int(pct * 100)}%",
                    )

                results = extract_video_palette(
                    temp_video_path,
                    num_colors=num_vid_colors,
                    interval_seconds=interval_sec,
                    progress_callback=update_progress,
                )

                progress_bar.empty()
                st.success(
                    f"Analyzed {len(results['frame_results'])} frames "
                    f"(Duration: {results['duration']:.1f}s | FPS: {results['fps']:.1f})"
                )

                overall_colors = results["overall_colors"]
                overall_pcts = results["overall_percentages"]

                # 1. Overall Video Palette
                st.markdown("#### Overall Video Color Palette")
                overall_bar = create_palette_bar(overall_colors, overall_pcts)
                st.image(overall_bar, use_container_width=True)
                display_color_swatches(overall_colors, overall_pcts)

                # 2. Color Timeline across the Video
                st.markdown("#### Color Timeline (How Dominant Colors Change Over Time)")
                timeline_img = create_color_timeline(results["frame_results"])
                st.image(
                    timeline_img,
                    caption="Left (0s) → Right (End of Video)",
                    use_container_width=True,
                )

                # 3. Download Buttons
                st.markdown("#### Download Video Palette")
                v_dl1, v_dl2 = st.columns(2)
                with v_dl1:
                    vid_png = generate_palette_png_bytes(
                        overall_colors,
                        overall_pcts,
                        title=f"Overall Video Palette: {uploaded_video.name}",
                    )
                    st.download_button(
                        label="⬇️ Download Video Palette (PNG)",
                        data=vid_png,
                        file_name="video_color_palette.png",
                        mime="image/png",
                    )
                with v_dl2:
                    vid_csv = generate_palette_csv(overall_colors, overall_pcts)
                    st.download_button(
                        label="⬇️ Download Video Color Data (CSV)",
                        data=vid_csv,
                        file_name="video_color_palette.csv",
                        mime="text/csv",
                    )

                # 4. Individual Sampled Frames
                st.markdown("#### Individual Sampled Frame Palettes")
                with st.expander("View frame-by-frame palettes", expanded=False):
                    for item in results["frame_results"]:
                        f_col1, f_col2 = st.columns([1, 2])
                        with f_col1:
                            st.image(
                                item["frame_rgb"],
                                caption=f"Time: {item['timestamp']:.1f}s",
                                use_container_width=True,
                            )
                        with f_col2:
                            f_bar = create_palette_bar(
                                item["colors"], item["percentages"], height=80
                            )
                            st.image(f_bar, use_container_width=True)
                            hex_list = "  |  ".join(
                                f"{rgb_to_hex(c)} ({p:.0f}%)"
                                for c, p in zip(item["colors"], item["percentages"])
                            )
                            st.caption(hex_list)
                        st.divider()

            except Exception as e:
                st.error(f"Error processing video: {e}")
            finally:
                if temp_video_path and os.path.exists(temp_video_path):
                    os.remove(temp_video_path)