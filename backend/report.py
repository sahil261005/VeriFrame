import html
import logging

import agents.judge as judge

logger = logging.getLogger(__name__)

# weasyprint is heavy because of cairo and pango, so we only import it when someone asks for a pdf
# that way it doesnt sit in memory on the 512mb server for every request
def _load_weasyprint():
    try:
        from weasyprint import HTML
        return HTML
    except Exception as err:
        logger.warning(f"weasyprint could not be imported: {err}. falling back to plain html report.")
        return None


def _team_section(report_dict):
    """what every agent on the team found and how the judge added it up"""
    team = report_dict["team"]
    esc = lambda text: html.escape(str(text))
    cards = [("Lead investigator", [team["lead"]["first_impression"]])]
    for f in team["findings"].values():
        o, m = f.get("opinion"), f.get("measurement")
        rows = [f"Question: {f['question']}"] if f.get("question") else []
        average = ", average of two looks" if f.get("second_look") else ""
        rows += [f"Opinion ({o['fake_score']:.2f}{average}): {o['summary']}"] if o else []
        rows += [f"{m['name']}: {m['text']}"] if m else []
        rows += [f"Tools used: {', '.join(t.replace('_', ' ') for t in f['tools'])}"] if f.get("tools") else []
        rows += [f"Sent back by the skeptic: {f['second_look']}"] if f.get("second_look") else []
        cards.append((f.get("title", "Source and sound"), rows or [f.get("summary") or f.get("error", "No result")]))
    if team["skeptic"].get("summary"):
        cards.append(("Skeptic", [team["skeptic"]["summary"]]))
    cards.append(("Judge (plus points speak for fake, minus points for real)",
                  [f"{e['points']:+.2f}  {e['source']}" for e in team["evidence"]]
                  + [", ".join(f"{judge.LABELS[judge.VERDICTS[kind]]}: {score * 100:.0f} of 100" for kind, score in team["scores"].items())]))
    body = "".join(
        f'<div class="agent-card"><div class="agent-name">{esc(title)}</div>' + "".join(f"<div>{esc(r)}</div>" for r in rows) + "</div>"
        for title, rows in cards
    )
    return f'<div class="section"><div class="section-title">What the team said</div>{body}</div>'


def generate_pdf(report_dict: dict) -> bytes:
    """makes a pdf from the report dict, or returns the html as bytes if weasyprint isnt available"""
    
    video = report_dict.get("video_metadata", {})
    verdict = report_dict.get("verdict", "UNCERTAIN")
    label = judge.LABELS.get(verdict, verdict.replace("_", " ").capitalize())
    color = {"AUTHENTIC": "#0b7a63", "UNCERTAIN": "#96690a"}.get(verdict, "#d63a17")
    quality = video.get("robustness_score", 1.0)

    # html template with inline css
    html_content = f"""
    <html>
    <head>
        <meta charset="utf-8">
        <title>VeriFrame report</title>
        <style>
            body {{ font-family: Archivo, 'Helvetica Neue', Helvetica, Arial, sans-serif; color: #14181a; margin: 40px; line-height: 1.5; }}
            h1 {{ font-size: 52px; line-height: 1; letter-spacing: -1.5px; margin: 18px 0 10px; color: {color}; }}
            .header {{ border-bottom: 4px solid #14181a; padding-bottom: 20px; margin-bottom: 30px; }}
            .section {{ margin-bottom: 34px; }}
            .section-title {{ font-size: 24px; font-weight: bold; letter-spacing: -0.4px; margin-bottom: 12px; }}
            .meta-table {{ border-collapse: collapse; }}
            .meta-table th, .meta-table td {{ text-align: left; padding: 4px 28px 4px 0; vertical-align: top; }}
            .meta-table th {{ font-weight: normal; color: #5d6668; }}
            .agent-card {{ border-top: 1px solid #c9cecd; padding: 12px 0 16px; page-break-inside: avoid; }}
            .agent-name, .timestamp {{ font-weight: bold; }}
            .explanation-item {{ margin-bottom: 10px; }}
        </style>
    </head>
    <body>
        <div class="header">
            <div>VeriFrame report for {html.escape(video.get('filename', 'an unnamed video'))}</div>
            <h1>{label}</h1>
            <div>{report_dict.get('confidence', 0.0) * 100:.0f} out of 100, where 100 is certainly fake</div>
            <div>AI agents made this report and they can be wrong. Do not use it as the only proof against someone.</div>
        </div>

        <div class="section">
            <div class="section-title">The video</div>
            <table class="meta-table">
                <tr><th>Length</th><td>{video.get('duration', 0.0):.1f} seconds</td></tr>
                <tr><th>Size</th><td>{video.get('width', 0)} × {video.get('height', 0)}</td></tr>
                <tr><th>Frames</th><td>{video.get('total_frames', 0)}, {video.get('fps', 0.0):.0f} per second</td></tr>
                <tr><th>File quality</th><td>{"High" if quality >= 0.8 else "Medium" if quality >= 0.5 else "Low"}</td></tr>
                <tr><th>All agents finished</th><td>{"No, the verdict rests on the others" if report_dict.get('is_partial_analysis', False) else "Yes"}</td></tr>
            </table>
        </div>

    """
    # reports from before the team existed have agent_breakdown instead
    html_content += _team_section(report_dict) if "team" in report_dict else f"""
        <div class="section">
            <div class="section-title">Agent Analysis Breakdown</div>
            
            <div class="agent-card">
                <div class="agent-name">Visual Forensics Agent</div>
                <div>Status: {report_dict.get('agent_breakdown', {}).get('visual_agent', {}).get('status', 'unknown')}</div>
                <div>Deepfake Score: {report_dict.get('agent_breakdown', {}).get('visual_agent', {}).get('score', 0.0):.2f}</div>
                <div>Flagged Frames Count: {report_dict.get('agent_breakdown', {}).get('visual_agent', {}).get('flagged_frames_count', 0)}</div>
            </div>

            <div class="agent-card">
                <div class="agent-name">Temporal Consistency Agent</div>
                <div>Status: {report_dict.get('agent_breakdown', {}).get('temporal_agent', {}).get('status', 'unknown')}</div>
                <div>Inconsistency Score: {report_dict.get('agent_breakdown', {}).get('temporal_agent', {}).get('score', 0.0):.2f}</div>
                <div>Optical Flow Spikes: {report_dict.get('agent_breakdown', {}).get('temporal_agent', {}).get('flow_anomalies_count', 0)}</div>
                <div>Facial Mesh Inconsistencies: {report_dict.get('agent_breakdown', {}).get('temporal_agent', {}).get('face_inconsistencies_count', 0)}</div>
            </div>

            <div class="agent-card">
                <div class="agent-name">Generative Video Agent</div>
                <div>Status: {report_dict.get('agent_breakdown', {}).get('generative_agent', {}).get('status', 'unknown')}</div>
                <div>AI-Generated Score: {report_dict.get('agent_breakdown', {}).get('generative_agent', {}).get('score', 0.0):.2f}</div>
                <div>Flagged Frames Count: {report_dict.get('agent_breakdown', {}).get('generative_agent', {}).get('flagged_frames_count', 0)}</div>
            </div>

            <div class="agent-card">
                <div class="agent-name">LLM Reasoning Agent</div>
                <div>Status: {report_dict.get('agent_breakdown', {}).get('llm_agent', {}).get('status', 'unknown')}</div>
                <div>Average Fake Rating: {report_dict.get('agent_breakdown', {}).get('llm_agent', {}).get('score', 0.0):.2f}</div>
                <div>Summary Assessment: {report_dict.get('agent_breakdown', {}).get('llm_agent', {}).get('reasoning', 'N/A')}</div>
            </div>

            <div class="agent-card">
                <div class="agent-name">Provenance &amp; C2PA Lineage Agent</div>
                <div>Status: {report_dict.get('agent_breakdown', {}).get('provenance_agent', {}).get('status', 'unknown')}</div>
                <div>Provenance Score: {report_dict.get('agent_breakdown', {}).get('provenance_agent', {}).get('score', 0.5):.2f}</div>
                <div>C2PA Compliant: {"Yes" if report_dict.get('agent_breakdown', {}).get('provenance_agent', {}).get('c2pa_compliant', False) else "No"}</div>
                <div>Content Credentials declare AI-generated: {"Yes" if report_dict.get('agent_breakdown', {}).get('provenance_agent', {}).get('c2pa_ai_generated', False) else "No"}</div>
                <div>C2PA Generator: {report_dict.get('agent_breakdown', {}).get('provenance_agent', {}).get('c2pa_generator') or 'n/a'}</div>
                <div>Encoder: {report_dict.get('agent_breakdown', {}).get('provenance_agent', {}).get('encoder', 'unknown')}</div>
                <div>Metadata Stripped: {"Yes" if report_dict.get('agent_breakdown', {}).get('provenance_agent', {}).get('metadata_stripped', True) else "No"}</div>
            </div>
        </div>
    """

    # add frame explanations if available
    frame_details = report_dict.get("frame_level_details", {})
    if frame_details:
        html_content += """
        <div class="section">
            <div class="section-title">Notes on single frames</div>
        """
        for ts, explanation in frame_details.items():
            html_content += f"""
            <div class="explanation-item">
                <div class="timestamp">{float(ts):.1f} s</div>
                <div>{html.escape(str(explanation))}</div>
            </div>
            """
        html_content += "</div>"

    html_content += """
    </body>
    </html>
    """

    # turn it into a pdf if weasyprint works, otherwise just return the html
    HTML = _load_weasyprint()
    if HTML is not None:
        try:
            pdf_bytes = HTML(string=html_content).write_pdf()
            return pdf_bytes
        except Exception as e:
            logger.error(f"error rendering PDF with weasyprint: {e}. returning raw HTML instead.", exc_info=True)
            return html_content.encode("utf-8")
    else:
        # fallback to plain html bytes
        return html_content.encode("utf-8")
