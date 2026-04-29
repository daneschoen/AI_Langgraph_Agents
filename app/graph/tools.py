from __future__ import annotations

import io
from typing import Any, Optional

import httpx
import pandas as pd
from bs4 import BeautifulSoup
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import tool
from langchain_experimental.tools import PythonREPLTool
from scipy import stats


# ---------------------------------------------------------------------------
# Web search tool (wraps Tavily)
# ---------------------------------------------------------------------------


def build_web_search_tool(tavily_api_key: str) -> TavilySearchResults:
    """Return a configured TavilySearchResults tool."""
    import os

    os.environ.setdefault("TAVILY_API_KEY", tavily_api_key)
    return TavilySearchResults(max_results=5)


# ---------------------------------------------------------------------------
# URL scraper tool
# ---------------------------------------------------------------------------


@tool
def scrape_url(url: str) -> str:
    """Fetch a web page and return the first 4000 characters of visible text.

    Args:
        url: The full URL to scrape.

    Returns:
        Extracted plain text (up to 4000 characters) or an error message.
    """
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (compatible; ResearchBot/1.0; "
                "+https://datasciencery.ai/bot)"
            )
        }
        response = httpx.get(url, headers=headers, timeout=15, follow_redirects=True)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        # Remove script/style tags
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)
        # Collapse excessive blank lines
        lines = [line for line in text.splitlines() if line.strip()]
        cleaned = "\n".join(lines)
        return cleaned[:4000]
    except Exception as exc:
        return f"Error scraping {url}: {exc}"


# ---------------------------------------------------------------------------
# DataFrame loader tool
# ---------------------------------------------------------------------------


@tool
def load_dataframe(source: str, file_format: Optional[str] = None) -> str:
    """Load a CSV or JSON file/URL into a pandas DataFrame and return a summary.

    Args:
        source: File path or URL to a CSV or JSON dataset.
        file_format: Optional explicit format ('csv' or 'json'). If omitted,
                     inferred from the file extension.

    Returns:
        A textual summary including shape, dtypes, and basic statistics.
    """
    try:
        fmt = file_format or ("json" if source.endswith(".json") else "csv")
        if fmt == "json":
            df = pd.read_json(source)
        else:
            df = pd.read_csv(source)

        buf = io.StringIO()
        buf.write(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns\n\n")
        buf.write("Columns and dtypes:\n")
        for col, dtype in df.dtypes.items():
            buf.write(f"  {col}: {dtype}\n")
        buf.write("\nBasic statistics (numeric columns):\n")
        buf.write(df.describe().to_string())
        buf.write("\n\nFirst 5 rows:\n")
        buf.write(df.head().to_string())
        return buf.getvalue()
    except Exception as exc:
        return f"Error loading dataframe from '{source}': {exc}"


# ---------------------------------------------------------------------------
# Statistical tests tool
# ---------------------------------------------------------------------------


@tool
def statistical_tests(
    data: list[float],
    test: str = "normality",
    data2: Optional[list[float]] = None,
) -> str:
    """Run a statistical test on a numeric dataset.

    Args:
        data: Primary list of numeric values.
        test: One of 'normality', 'correlation', 't_test'.
        data2: Second list required for 'correlation' and 't_test'.

    Returns:
        Human-readable test result with statistic and p-value.
    """
    try:
        if test == "normality":
            stat, p = stats.shapiro(data)
            verdict = "normally distributed" if p > 0.05 else "NOT normally distributed"
            return (
                f"Shapiro-Wilk normality test\n"
                f"  Statistic : {stat:.6f}\n"
                f"  p-value   : {p:.6f}\n"
                f"  Verdict   : Data is {verdict} at α=0.05"
            )

        elif test == "correlation":
            if data2 is None:
                return "Error: 'data2' is required for correlation test."
            corr, p = stats.pearsonr(data, data2)
            direction = "positive" if corr > 0 else "negative"
            strength = (
                "strong" if abs(corr) > 0.7
                else "moderate" if abs(corr) > 0.4
                else "weak"
            )
            return (
                f"Pearson correlation test\n"
                f"  r         : {corr:.6f}\n"
                f"  p-value   : {p:.6f}\n"
                f"  Verdict   : {strength} {direction} correlation"
                + (" (statistically significant)" if p < 0.05 else " (not significant)")
            )

        elif test == "t_test":
            if data2 is None:
                return "Error: 'data2' is required for t-test."
            stat, p = stats.ttest_ind(data, data2)
            return (
                f"Independent samples t-test\n"
                f"  t-statistic : {stat:.6f}\n"
                f"  p-value     : {p:.6f}\n"
                f"  Verdict     : {'Significant difference' if p < 0.05 else 'No significant difference'}"
                f" between groups at α=0.05"
            )

        else:
            return f"Unknown test '{test}'. Valid options: normality, correlation, t_test."

    except Exception as exc:
        return f"Error running '{test}' test: {exc}"


# ---------------------------------------------------------------------------
# Python REPL tool
# ---------------------------------------------------------------------------


def build_python_repl_tool() -> PythonREPLTool:
    """Return a configured PythonREPLTool."""
    return PythonREPLTool()


# ---------------------------------------------------------------------------
# Convenience factory that returns all tools as a named dict
# ---------------------------------------------------------------------------


def build_all_tools(tavily_api_key: str) -> dict[str, Any]:
    """Build and return all tools keyed by name."""
    return {
        "web_search": build_web_search_tool(tavily_api_key),
        "scrape_url": scrape_url,
        "load_dataframe": load_dataframe,
        "statistical_tests": statistical_tests,
        "python_repl": build_python_repl_tool(),
    }
