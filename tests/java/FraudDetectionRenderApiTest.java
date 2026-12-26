import io.restassured.RestAssured;
import io.restassured.http.ContentType;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import static io.restassured.RestAssured.given;
import static org.hamcrest.Matchers.*;

class FraudDetectionRenderApiTest {

    @BeforeAll
    static void setup() {
        RestAssured.baseURI = "https://credit-card-fraud-detection-gtyp.onrender.com";
    }

    @Test
    void shouldLoadHomePage() {
        given()
        .when()
            .get("/")
        .then()
            .statusCode(200)
            .body(notNullValue());
    }

    @Test
    void shouldSendFraudPredictionRequest() {
        String requestBody = """
                {
                  "Amount": 149.99,
                  "Time": 1200
                }
                """;

        given()
            .contentType(ContentType.JSON)
            .accept(ContentType.JSON)
            .body(requestBody)
        .when()
            .post("/predict")
        .then()
            .statusCode(anyOf(is(200), is(201)))
            .body(notNullValue());
    }
}
