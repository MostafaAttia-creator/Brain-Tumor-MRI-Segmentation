from pydantic import BaseModel


class PredictionResponse(BaseModel):
    has_tumor: bool
    tumor_percentage: float
    annotated_image: str