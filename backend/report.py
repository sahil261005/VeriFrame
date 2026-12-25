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
    cards.append(("Judge: evidence points (plus speaks for fake, minus for real)",
                  [f"{e['points']:+.1f}  {e['source']}" for e in team["evidence"]]
                  + [", ".join(f"{judge.LABELS[judge.VERDICTS[kind]]}: {score * 100:.0f} of 100" for kind, score in team["scores"].items())]))
    body = "".join(
        f'<div class="agent-card"><div class="agent-name">{esc(title)}</div>' + "".join(f"<div>{esc(r)}</div>" for r in rows) + "</div>"
        for title, rows in cards
    )
    return f'<div class="section"><div class="section-title">How the team decided</div>{body}</div>'


def generate_pdf(report_dict: dict) -> bytes:
    """makes a pdf from the report dict, or returns the html as bytes if weasyprint isnt available"""
    
    # html template with inline css
    html_content = f"""
    <html>
    <head>
        <meta charset="utf-8">
        <title>VeriFrame Analysis Report</title>
        <style>
            body {{
                font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
                color: #333;
                margin: 40px;
                line-height: 1.6;
            }}
            .header {{
                border-bottom: 2px solid #3b82f6;
                padding-bottom: 20px;
                margin-bottom: 30px;
            }}
            .header h1 {{
                margin: 0;
                color: #1e3a8a;
                font-size: 28px;
            }}
            .verdict-badge {{
                display: inline-block;
                padding: 10px 20px;
                font-size: 18px;
                font-weight: bold;
                border-radius: 4px;
                color: #fff;
                margin-top: 15px;
            }}
            .badge-manipulated, .badge-ai_generated, .badge-face_swap, .badge-altered {{
                background-color: #ef4444;
            }}
            .badge-authentic {{
                background-color: #10b981;
            }}
            .badge-uncertain {{
                background-color: #f59e0b;
            }}
            .section {{
                margin-bottom: 30px;
            }}
            .section-title {{
                font-size: 20px;
                color: #1e3a8a;
                border-bottom: 1px solid #e5e7eb;
                padding-bottom: 5px;
                margin-bottom: 15px;
            }}
            .meta-table {{
                width: 100%;
                border-collapse: collapse;
                margin-bottom: 20px;
            }}
            .meta-table td, .meta-table th {{
                padding: 8px 12px;
                border: 1px solid #e5e7eb;
                text-align: left;
            }}
            .meta-table th {{
                background-color: #f9fafb;
                font-weight: bold;
                width: 30%;
            }}
            .agent-card {{
                border: 1px solid #e5e7eb;
                border-radius: 6px;
                padding: 15px;
                margin-bottom: 15px;
                background-color: #f9fafb;
            }}
            .agent-name {{
                font-weight: bold;
                font-size: 16px;
                color: #2563eb;
                margin-bottom: 5px;
            }}
            .explanation-item {{
                margin-bottom: 15px;
                padding-left: 15px;
                border-left: 3px solid #3b82f6;
            }}
            .timestamp {{
                font-weight: bold;
                color: #4b5563;
            }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>VeriFrame Analysis Report</h1>
            <p>Video Analysis File: {html.escape(report_dict.get('video_metadata', {}).get('filename', 'N/A'))}</p>
            
            <div class="verdict-badge badge-{report_dict.get('verdict', 'UNCERTAIN').lower()}">
                VERDICT: {report_dict.get('verdict', 'UNCERTAIN').replace('_', ' ')} ({(report_dict.get('confidence', 0.0) * 100):.1f}% fake score)
            </div>
        </div>

        <div class="section">
            <div class="section-title">Video Metadata</div>
            <table class="meta-table">
                <tr>
                    <th>Duration</th>
                    <td>{report_dict.get('video_metadata', {}).get('duration', 0.0):.2f} seconds</td>
                </tr>
                <tr>
                    <th>Resolution</th>
                    <td>{report_dict.get('video_metadata', {}).get('width', 0)}x{report_dict.get('video_metadata', {}).get('height', 0)}</td>
                </tr>
                <tr>
                    <th>FPS / Frame Count</th>
                    <td>{report_dict.get('video_metadata', {}).get('fps', 0.0):.1f} / {report_dict.get('video_metadata', {}).get('total_frames', 0)} frames</td>
                </tr>
                <tr>
                    <th>Adversarial Robustness Score</th>
                    <td>{report_dict.get('video_metadata', {}).get('robustness_score', 1.0):.2f} / 1.00</td>
                </tr>
                <tr>
                    <th>Partial Analysis (Failure Fallback)</th>
                    <td>{"Yes (some agents failed to run)" if report_dict.get('is_partial_analysis', False) else "No (all agents ran successfully)"}</td>
                </tr>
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
            <div class="section-title">Frame-by-Frame Forensics Notes</div>
        """
        for ts, explanation in frame_details.items():
            html_content += f"""
            <div class="explanation-item">
                <div class="timestamp">Frame Timestamp: {ts}s</div>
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
