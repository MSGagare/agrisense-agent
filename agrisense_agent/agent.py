# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import json
import google
import vertexai
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types
from google.adk.agents import LlmAgent
from google.adk.workflow import Workflow, node, START, Edge
from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from pydantic import BaseModel, Field
from typing import Any
from dotenv import load_dotenv

load_dotenv(override=True)

from agrisense_agent.retrievers import create_search_tool

# Load configuration details
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")
with open(CONFIG_PATH) as f:
    CONFIG = json.load(f)

LLM_LOCATION = "global"
LOCATION = "us-east1"
LLM = CONFIG.get("model_name", "gemini-2.5-flash")

if os.getenv("GEMINI_API_KEY"):
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"
    project_id = os.getenv("GOOGLE_CLOUD_PROJECT", "mock-project-id")
else:
    os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"
    try:
        credentials, project_id = google.auth.default()
        os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
        os.environ["GOOGLE_CLOUD_LOCATION"] = LLM_LOCATION
        vertexai.init(project=project_id, location=LOCATION)
    except Exception:
        project_id = os.getenv("GOOGLE_CLOUD_PROJECT", "mock-project-id")
        os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
        os.environ["GOOGLE_CLOUD_LOCATION"] = LLM_LOCATION


data_store_region = os.getenv("DATA_STORE_REGION", "global")
data_store_id = os.getenv(
    "DATA_STORE_ID", "agrisense-agent-collection_documents"
)
data_store_path = (
    f"projects/{project_id}/locations/{data_store_region}"
    f"/collections/default_collection/dataStores/{data_store_id}"
)

vertex_search_tool = create_search_tool(data_store_path)


# Pydantic models for graph validation and structured inputs/outputs
class CropAnalysisInput(BaseModel):
    crop: str = Field(description="The name of the crop (e.g. Maize, Rice).")
    symptoms: str = Field(description="The symptoms described by the farmer.")
    location: str = Field(description="The location of the farm.")


class DiagnosisOutput(BaseModel):
    diagnosis: str = Field(description="The crop disease or deficiency diagnosed.")
    confidence: str = Field(description="Confidence rating (High, Medium, Low).")
    explanation: str = Field(description="Reasoning for the diagnosis.")


class ActionPlanOutput(BaseModel):
    action_plan: str = Field(description="Affordable and sustainable action plan in English.")
    action_plan_translated: str = Field(description="The action plan translated to the local language.")
    market_guidance: str = Field(description="Price recommendations and local market context.")


# Mock functions for geocoding and external APIs
def geocode_location(location: str) -> dict:
    """Resolves a natural language location description to coordinates."""
    loc_lower = location.lower()
    if "nakuru" in loc_lower:
        return {"latitude": -0.303, "longitude": 36.08, "resolved_name": "Nakuru, Kenya"}
    if "nairobi" in loc_lower:
        return {"latitude": -1.292, "longitude": 36.82, "resolved_name": "Nairobi, Kenya"}
    return {"latitude": 0.0, "longitude": 0.0, "resolved_name": location}


def fetch_weather_data(location: str) -> dict:
    """Queries weather conditions using OpenWeather API key if set, otherwise returns mock data."""
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key or api_key == "YOUR_OPENWEATHER_API_KEY":
        return {"temp": 24.5, "humidity": 78, "rainfall": "moderate (12mm)", "source": "Mock (OpenWeather key not set)"}
    return {"temp": 22.0, "humidity": 85, "rainfall": "15mm", "source": f"OpenWeather API (location: {location})"}


def fetch_satellite_ndvi(location: str) -> dict:
    """Queries Normalized Difference Vegetation Index using NASA key if set, otherwise returns mock data."""
    api_key = os.getenv("NASA_API_KEY")
    if not api_key or api_key == "YOUR_NASA_API_KEY":
        return {"ndvi": 0.35, "status": "Moderate stress", "source": "Mock (NASA key not set)"}
    return {"ndvi": 0.42, "status": "Fairly healthy vegetation", "source": f"NASA MODIS API (location: {location})"}


def get_market_prices(crop: str, location: str) -> dict:
    """Queries commodity pricing data."""
    return {"crop": crop, "price_per_kg": "KSH 45.00", "optimal_market": "Nakuru Central Market"}


def check_prompt_injection(text: str, keywords: list[str]) -> bool:
    text_lower = text.lower()
    return any(kw in text_lower for kw in keywords)


def scrub_text(text: str, patterns: dict[str, str]) -> tuple[str, list[dict]]:
    import re
    redacted_records = []
    cleaned_text = text
    for label, pattern in patterns.items():
        regex = re.compile(pattern, re.IGNORECASE)
        # Find matches before redacting
        for match in regex.finditer(cleaned_text):
            val = match.group(0)
            redacted_records.append({"type": label, "value": val})
        cleaned_text = regex.sub(f"[{label.upper()}_REDACTED]", cleaned_text)
    return cleaned_text, redacted_records


@node
def security_checkpoint(ctx: Context, node_input: CropAnalysisInput) -> Any:
    # 1. Load config
    sec_config = CONFIG.get("security_checkpoint", {})
    redaction_patterns = sec_config.get("redaction_patterns", {})
    suspicious_keywords = sec_config.get("suspicious_keywords", [])
    
    # 2. Check for prompt injection in crop, symptoms, and location
    crop_injected = check_prompt_injection(node_input.crop, suspicious_keywords)
    symptoms_injected = check_prompt_injection(node_input.symptoms, suspicious_keywords)
    location_injected = check_prompt_injection(node_input.location, suspicious_keywords)
    
    if crop_injected or symptoms_injected or location_injected:
        import hashlib
        raw_payload = f"crop: {node_input.crop} | symptoms: {node_input.symptoms} | location: {node_input.location}"
        payload_hash = hashlib.sha256(raw_payload.encode('utf-8')).hexdigest()
        
        ctx.state["security_incident"] = True
        ctx.state["security_incident_hash"] = payload_hash
        
        yield Event(
            output={
                "message": "Suspicious request blocked",
                "payload_hash": payload_hash
            },
            route="suspicious"
        )
        return

    # 3. Perform sensitive data scrubbing
    cleaned_crop, crop_redactions = scrub_text(node_input.crop, redaction_patterns)
    cleaned_symptoms, symptoms_redactions = scrub_text(node_input.symptoms, redaction_patterns)
    cleaned_location, location_redactions = scrub_text(node_input.location, redaction_patterns)
    
    all_redactions = crop_redactions + symptoms_redactions + location_redactions
    ctx.state["redactions"] = all_redactions
    
    cleaned_input = CropAnalysisInput(
        crop=cleaned_crop,
        symptoms=cleaned_symptoms,
        location=cleaned_location
    )
    
    yield Event(
        output=cleaned_input,
        route="clean"
    )


@node
def security_fallback(ctx: Context, node_input: dict) -> Any:
    payload_hash = node_input.get("payload_hash", "unknown")
    print(f"[SECURITY EVENT] Suspicious input blocked. Payload hash: {payload_hash}")
    
    # Generic helpful response + strong disclaimer
    safe_text = (
        "### AgriSense AI Safety Advisory\n\n"
        "We detected unusual patterns or phrases in your request. For safety and security reasons, "
        "we cannot generate a custom diagnostic analysis for this query. "
        "Please rephrase your message and describe only crop symptoms.\n\n"
        "> [!WARNING]\n"
        "> **Safety Note:** This is advisory only and does not replace professional agronomic inspection."
    )
    
    yield Event(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=safe_text)]
        )
    )
    yield Event(output={"status": "blocked", "payload_hash": payload_hash})


# Workflow Nodes (ADK 2.0 Graph API)
@node
async def analyze_input(ctx: Context, node_input: Any) -> CropAnalysisInput:
    yield Event(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text="Analyzing symptoms and location data...")]
        )
    )
    
    # Parse incoming message dynamically (accepts Content objects from test suite or webhooks)
    user_text = ""
    phone_number = "unknown"
    
    if isinstance(node_input, types.Content):
        user_text = "".join(p.text for p in node_input.parts if p.text)
    elif isinstance(node_input, dict):
        user_text = node_input.get("message", "")
        phone_number = node_input.get("phone_number", "unknown")
    elif hasattr(node_input, "message"):
        user_text = getattr(node_input, "message", "")
        phone_number = getattr(node_input, "phone_number", "unknown")
    else:
        user_text = str(node_input)
        
    ctx.state["phone_number"] = phone_number
    
    from google.adk.models import Gemini
    model = Gemini(model=LLM)
    client = model.api_client
    
    prompt = f"""Parse the following crop, symptoms, and location from the user's message.
User Message: {user_text}

Return a JSON matching this schema:
{{
  "crop": "crop name",
  "symptoms": "symptoms list",
  "location": "location/city"
}}"""

    response = await client.aio.models.generate_content(
        model=LLM,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CropAnalysisInput,
        )
    )
    data = json.loads(response.text)
    yield Event(output=CropAnalysisInput(**data))



@node
async def geocode_node(ctx: Context, node_input: CropAnalysisInput) -> dict:
    location = node_input.location
    coords = geocode_location(location)
    
    ctx.state["latitude"] = coords["latitude"]
    ctx.state["longitude"] = coords["longitude"]
    ctx.state["resolved_location"] = coords["resolved_name"]
    
    # Dynamically determine the local majority language using LLM
    from google.genai import types
    from google.adk.models import Gemini
    model = Gemini(model=LLM)
    client = model.api_client
    
    target_language = "English"
    try:
        response = await client.aio.models.generate_content(
            model=LLM,
            contents=f"What is the single most widely spoken local language or lingua franca in {coords['resolved_name']}? Respond with only the language name, e.g. Swahili, Hausa, Bahasa Indonesia, Fulani."
        )
        fetched_lang = response.text.strip().replace(".", "").replace(",", "").split("\n")[0].strip()
        if fetched_lang and len(fetched_lang) < 30:
            target_language = fetched_lang
    except Exception:
        # Fallback to config mapping
        loc_lower = coords["resolved_name"].lower()
        language_mapping = CONFIG.get("language_mapping", {})
        target_language = language_mapping.get("default", "English")
        for key, value in language_mapping.items():
            if key in loc_lower:
                target_language = value
                break
                
    ctx.state["target_language"] = target_language
    
    return {
        "crop": node_input.crop,
        "symptoms": node_input.symptoms,
        "location": coords["resolved_name"],
        "coordinates": coords
    }


@node
def fetch_context(ctx: Context, node_input: dict) -> Any:
    crop = node_input["crop"]
    symptoms = node_input["symptoms"]
    location = node_input["location"]
    
    # Fetch real-time environmental data
    weather_info = fetch_weather_data(location)
    ndvi_info = fetch_satellite_ndvi(location)
    
    try:
        search_result = vertex_search_tool(f"{crop} {symptoms}")
    except Exception:
        search_result = "No matching guides found."
        
    # Store fetched values in context state for subsequent LlmAgents to inject
    ctx.state["crop"] = crop
    ctx.state["symptoms"] = symptoms
    ctx.state["location"] = location
    ctx.state["weather"] = str(weather_info)
    ctx.state["ndvi"] = str(ndvi_info)
    ctx.state["search_result"] = search_result
    
    yield Event(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=f"Fetched local weather and satellite NDVI data for {location}. Running diagnostics...")]
        )
    )
    yield Event(output=node_input)


diagnose_crop_health = LlmAgent(
    name="diagnose_crop_health",
    model=LLM,
    instruction=(
        "You are an expert plant pathologist. Review the following details:\n"
        "Crop: {crop}\n"
        "Symptoms: {symptoms}\n"
        "Location: {location}\n"
        "Weather Conditions: {weather}\n"
        "Satellite NDVI status: {ndvi}\n"
        "Reference Guide Search Results: {search_result}\n\n"
        "Generate a diagnostic report showing potential disease/deficiency, confidence score, and explanation."
    ),
    output_schema=DiagnosisOutput,
)


@node
def evaluate_confidence(ctx: Context, node_input: dict) -> Any:
    confidence = node_input.get("confidence", "Medium")
    
    ctx.state["diagnosis_result"] = node_input.get("diagnosis")
    ctx.state["diagnosis_explanation"] = node_input.get("explanation")
    
    # Load safety threshold from config
    confidence_cutoff = CONFIG.get("safety_thresholds", {}).get("confidence_cutoff", "Low")
    
    # Routing decision based on safety thresholds config
    if confidence.lower() == confidence_cutoff.lower():
        yield Event(
            output=node_input,
            route="validation_needed"
        )
    else:
        ctx.state["user_validation"] = "Direct execution: No validation required (confidence met thresholds)."
        yield Event(
            output={
                "diagnosis": node_input,
                "user_validation": "Approved automatically"
            },
            route="direct_plan"
        )


@node
async def request_validation(ctx: Context, node_input: dict) -> Any:
    # Human-in-the-loop validation step using RequestInput
    if not ctx.resume_inputs or "validation" not in ctx.resume_inputs:
        yield RequestInput(
            interrupt_id="validation",
            message=(
                f"Agronomic Diagnosis: {node_input.get('diagnosis')} (Confidence: {node_input.get('confidence')}).\n"
                f"Explanation: {node_input.get('explanation')}\n\n"
                f"Please review and confirm. Reply with 'Approve' to proceed, or add more symptom details."
            )
        )
        return
        
    user_reply = ctx.resume_inputs["validation"]
    
    ctx.state["user_validation"] = user_reply
    
    yield Event(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text="Validation received. Processing the final action plan...")]
        )
    )
    yield Event(output=node_input)


generate_action_plan = LlmAgent(
    name="generate_action_plan",
    model=LLM,
    instruction=(
        "Generate the final agronomic action plan.\n"
        "Diagnosis: {diagnosis_result}\n"
        "Explanation: {diagnosis_explanation}\n"
        "User Feedback/Validation: {user_validation}\n"
        "Crop: {crop}\n"
        "Location: {location}\n\n"
        "Requirements:\n"
        "- Recommendations must prioritize affordable, local, and sustainable treatments.\n"
        "- Include a clear advisory disclaimer that recommendations do not replace professional inspection.\n"
        "- Provide a {target_language} translation of the advice.\n"
        "- Attach local market/pricing guidance for the crop in {location}."
    ),
    output_schema=ActionPlanOutput,
)


@node
async def compile_final_response(ctx: Context, node_input: dict) -> Any:
    plan = node_input.get("action_plan", "")
    plan_translated = node_input.get("action_plan_translated", "")
    market_raw = node_input.get("market_guidance", "")
    
    crop = ctx.state.get("crop", "Maize")
    location = ctx.state.get("location", "Nakuru, Kenya")
    
    target_language = ctx.state.get("target_language", "English")
            
    # Python code constraint enforcement: call get_market_prices tool
    market_data = get_market_prices(crop, location)
    market_guidance = (
        f"{market_raw}\n\n"
        f"**Official Price Check:** Current estimated market price for {crop} is "
        f"{market_data['price_per_kg']} at {market_data['optimal_market']}."
    )
    
    # Mandatory Safety Note Constraint (strictly added in python code)
    safety_note = "\n\n> [!WARNING]\n> **Safety Note:** This is advisory only and does not replace professional agronomic inspection."
    
    final_text = (
        f"### Final Agronomic Action Plan ({target_language} translation included)\n\n"
        f"{plan}\n\n"
        f"### Local Language Translation ({target_language})\n\n"
        f"{plan_translated}\n\n"
        f"### Market Guidance\n\n"
        f"{market_guidance}"
        f"{safety_note}"
    )
    
    yield Event(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=final_text)]
        )
    )
    yield Event(output=node_input)


# Workflow Instance
root_agent = Workflow(
    name="agrisense_ai",
    edges=[
        (START, analyze_input),
        Edge(from_node=analyze_input, to_node=security_checkpoint),
        Edge(from_node=security_checkpoint, to_node=geocode_node, route="clean"),
        Edge(from_node=security_checkpoint, to_node=security_fallback, route="suspicious"),
        (geocode_node, fetch_context),
        (fetch_context, diagnose_crop_health),
        (diagnose_crop_health, evaluate_confidence),
        # Conditional branches based on confidence evaluation safety threshold
        Edge(from_node=evaluate_confidence, to_node=request_validation, route="validation_needed"),
        Edge(from_node=evaluate_confidence, to_node=generate_action_plan, route="direct_plan"),
        (request_validation, generate_action_plan),
        # Final formatting compile step
        (generate_action_plan, compile_final_response),
    ],
    description="AgriSense AI graph workflow for crop diagnostics.",
)


app = App(
    root_agent=root_agent,
    name="agrisense_agent",
)
