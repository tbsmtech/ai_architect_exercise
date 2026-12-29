
import os
from pathlib import Path

from bs4 import BeautifulSoup
from markdownify import markdownify as md
from playwright.sync_api import sync_playwright
from dotenv import load_dotenv
from openai import OpenAI


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

load_dotenv()

URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html#cs"

BASE_DIR = Path(
    r"C:\Python-Bala\Python-Exercise\ai_architect_exercise\Hybrid_RAG"
)

OUTPUT_DIR = BASE_DIR / "data"

RAW_FILE = OUTPUT_DIR / "tnau_paddy_raw.md"
OUTPUT_FILE = OUTPUT_DIR / "tnau_paddy_schemes.md"

MODEL_NAME = "gpt-6-luna"


# --------------------------------------------------
# 2. Initialize OpenAI
# --------------------------------------------------

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError(
        "OPENAI_API_KEY not found. Check your .env file."
    )

client = OpenAI(api_key=api_key)


# --------------------------------------------------
# 3. Scrape webpage using Playwright
# --------------------------------------------------

def scrape_webpage(url: str) -> str:

    with sync_playwright() as p:

        browser = p.chromium.launch(headless=True)

        page = browser.new_page()

        print(f"Opening webpage: {url}")

        page.goto(
            url,
            wait_until="domcontentloaded",
            timeout=60000
        )

        page.wait_for_timeout(2000)

        html_content = page.content()

        browser.close()

    return html_content


# --------------------------------------------------
# 4. Extract and clean webpage content
# --------------------------------------------------

def extract_page_content(html_content: str) -> str:

    soup = BeautifulSoup(html_content, "html.parser")

    # Remove irrelevant webpage elements
    for tag in soup([
        "script",
        "style",
        "noscript",
        "iframe",
        "meta",
        "link",
        "nav",
        "footer"
    ]):
        tag.decompose()

    # Convert webpage content into preliminary Markdown
    raw_markdown = md(
        str(soup.body if soup.body else soup),
        heading_style="ATX",
        strip=["img"]
    )

    # Remove excessive blank lines
    cleaned_lines = [
        line.rstrip()
        for line in raw_markdown.splitlines()
    ]

    final_lines = []
    blank_count = 0

    for line in cleaned_lines:

        if line == "":
            blank_count += 1

            if blank_count <= 2:
                final_lines.append(line)

        else:
            blank_count = 0
            final_lines.append(line)

    return "\n".join(final_lines)


# --------------------------------------------------
# 5. Use OpenAI to restructure Markdown
# --------------------------------------------------

def create_structured_markdown(raw_content: str) -> str:

    instructions = """
    You are an expert document structuring assistant
    specializing in agricultural scheme documentation
    and Knowledge Graph RAG preparation.

    OBJECTIVE
    ---------
    Convert the supplied TNAU Paddy Schemes webpage content
    into structured Markdown suitable for downstream
    Knowledge Graph entity and relationship extraction.

    SCOPE
    -----
    Include ALL schemes available in the supplied webpage:

    1. Tamil Nadu State Schemes
    2. Kerala State Schemes
    3. Karnataka State Schemes
    4. Central Government Schemes

    Do not restrict the output to Tamil Nadu.
    Do not omit schemes that appear less relevant to paddy.

    CORE PRESERVATION RULES
    -----------------------
    1. Preserve every scheme and component present in the source.
    2. Preserve original scheme names and component names.
    3. Preserve all benefits, subsidy amounts, percentages,
    eligibility conditions, officers and locations.
    4. Preserve dates, quantities, units, financial limits,
    implementation periods and other numerical information.
    5. Do not invent, assume, interpret or supplement facts.
    6. Do not use external knowledge.
    7. Do not silently correct apparent errors in the source.
    8. If information is missing, leave it as "Not specified".
    9. Do not merge separate schemes even if their names
    or descriptions are similar.
    10. Do not omit repeated information if it is explicitly
        stated separately for different schemes or components.

    HIERARCHY AND RELATIONSHIP PRESERVATION
    ---------------------------------------
    Maintain the following hierarchy:

    Geographical Scope
        State / Central Scheme Classification
            Scheme
                Scheme Description
                Component
                    Benefits
                    Subsidy
                    Eligibility
                    Contact Officers
                    Applicable Locations

    IMPORTANT RELATIONSHIP RULES
    ----------------------------
    1. Associate every component with its correct parent scheme.
    2. Keep scheme-level information separate from
    component-level information.
    3. Do not copy scheme-level officers into every component.
    4. Do not copy scheme-level eligibility into every component.
    5. Only associate an officer with a component when the
    source explicitly establishes that association.
    6. If officers are listed at scheme level, retain them
    at scheme level.
    7. Apply the same rule to eligibility and locations.
    8. Do not associate a benefit or subsidy with a component
    unless the source supports that association.
    9. Preserve the direction and meaning of relationships
    expressed in the original source.
    10. Do not create relationships merely because two items
        appear close to each other in the webpage.

    TABLE HANDLING
    --------------
    1. Carefully interpret the original table columns.
    2. Identify the scheme, component, benefit, eligibility
    and officer columns before restructuring table content.
    3. Keep information from each table row associated with
    the correct scheme and component.
    4. If a table row continues across multiple lines,
    reconstruct it using the surrounding column context.
    5. Do not assign an incomplete table fragment to a
    different scheme.
    6. Preserve numeric tables and their column headings
    as Markdown tables wherever practical.

    OUTPUT STRUCTURE
    ----------------

    # TNAU Paddy Schemes

    ## Geographical Scope: Tamil Nadu

    ### Scheme Category: State Level Schemes

    #### Scheme: [Original Scheme Name]

    ##### Scheme Description
    [Original description]

    ##### Scheme-Level Information
    [Only information explicitly applicable to the whole scheme]

    ##### Component: [Original Component Name]

    ###### Benefits
    - ...

    ###### Subsidy
    - ...

    ###### Eligibility
    - ...

    ###### Contact Officers
    - ...

    ###### Applicable Locations
    - ...

    Repeat for every component and scheme.

    Use the same structure for Kerala and Karnataka,
    with the appropriate geographical scope.

    For Central Government Schemes, use:

    ## Geographical Scope: Central

    ### Scheme Category: Central Schemes

    Continue with the same scheme and component structure.

    MISSING INFORMATION
    -------------------
    Use "Not specified" only when a field is genuinely
    absent from the source.

    Do not turn "Not specified" into an entity or relationship.

    Do not interpret missing information as zero, none,
    not eligible or not applicable.

    SOURCE TRACEABILITY
    -------------------
    Preserve the original source URL.

    Where practical, retain relevant section headings
    and original table labels to make source verification easier.

    FINAL VALIDATION
    ----------------
    Before returning the Markdown, verify:

    1. All four geographical scopes are represented
    wherever they exist in the source.
    2. All schemes have been retained.
    3. All components remain under their correct schemes.
    4. Benefits and subsidies have not been interchanged.
    5. Eligibility conditions are correctly associated.
    6. Contact officers are not incorrectly reassigned.
    7. Numerical values and units are unchanged.
    8. No external information or invented facts have
    been introduced.
    9. No source content has been silently omitted.

    Return only the final structured Markdown.
    Do not provide explanations or commentary.
    """


    print("Sending webpage content to OpenAI...")

    response = client.responses.create(
        model=MODEL_NAME,
        instructions=instructions,
        input=raw_content
    )

    structured_markdown = response.output_text

    if not structured_markdown:
        raise ValueError("OpenAI returned an empty response.")

    return structured_markdown


# --------------------------------------------------
# 6. Main execution
# --------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Scrape webpage
    html_content = scrape_webpage(URL)

    # Step 2: Extract webpage content
    raw_content = extract_page_content(html_content)

    raw_content = (
        "# TNAU Paddy Schemes\n\n"
        f"Source: {URL}\n\n"
        + raw_content
    )

    # Save original extracted content for comparison
    RAW_FILE.write_text(
        raw_content,
        encoding="utf-8"
    )

    print(f"Raw content saved: {RAW_FILE}")
    print(f"Raw content characters: {len(raw_content):,}")

    # Step 3: Structure content using OpenAI
    final_markdown = create_structured_markdown(raw_content)

    # # Add source information to final document
    # final_markdown = (
    #     "# TNAU Paddy Schemes\n\n"
    #     f"Source: {URL}\n\n"
    #     + final_markdown
    # )


    # Step 4: Save final Markdown
    OUTPUT_FILE.write_text(
        final_markdown,
        encoding="utf-8"
    )

    print("\nProcessing completed successfully!")
    print(f"Structured Markdown: {OUTPUT_FILE}")
    print(f"Total output characters: {len(final_markdown):,}")


if __name__ == "__main__":
    main()
