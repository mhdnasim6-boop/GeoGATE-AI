# API Documentation

The GeoGATE AI FastAPI backend exposes RESTful endpoints for programmatic access. All endpoints are prefixed with `/api/v1` (configurable in environment).

## Authentication
All API endpoints (except where noted) require an API key to be passed in the headers.

**Header:**
`X-API-Key: <YOUR_API_KEY>`

If the key is invalid or missing, the API responds with `403 Forbidden`.

## Error Handling
The API handles internal errors gracefully, returning structured JSON responses:

**Format:**
```json
{
  "detail": "Error message description."
}
```
- `400 Bad Request`: Validation errors or expected logic exceptions (e.g., Document Load Error).
- `500 Internal Server Error`: Uncaught application failures.

## Endpoints

### Health Check
`GET /api/v1/health`
Checks the operational status of the API and its underlying data stores.

**Response:** `200 OK`
```json
{
  "status": "ok",
  "version": "0.1.0"
}
```

*(Note: Future endpoints for chatting, ingestion, and quizzes will be registered under this router.)*
