import io.restassured.RestAssured;
import io.restassured.http.ContentType;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import static io.restassured.RestAssured.given;
import static org.hamcrest.Matchers.*;

class FraudDetectionRenderApiTest {

    // Veri setinin test bölümünden alınmış gerçek işlemler.
    private static final String FRAUD_TRANSACTION = """
            {
              "Time": 57007.0,
              "V1": -1.2712441917,
              "V2": 2.4626752685,
              "V3": -2.8513950033,
              "V4": 2.3244800653,
              "V5": -1.3722448898,
              "V6": -0.9481956865,
              "V7": -3.0652343617,
              "V8": 1.1669269479,
              "V9": -2.2687705884,
              "V10": -4.8811429269,
              "V11": 2.2551474887,
              "V12": -4.6863868976,
              "V13": 0.6523746685,
              "V14": -6.174288348,
              "V15": 0.594379608,
              "V16": -4.8496923871,
              "V17": -6.5365207353,
              "V18": -3.1190938816,
              "V19": 1.7154944198,
              "V20": 0.5604780757,
              "V21": 0.6529410513,
              "V22": 0.0819309764,
              "V23": -0.2213478312,
              "V24": -0.5235821592,
              "V25": 0.2242281619,
              "V26": 0.7563345227,
              "V27": 0.6328004773,
              "V28": 0.2501870928,
              "Amount": 0.01
            }
            """;

    private static final String NORMAL_TRANSACTION = """
            {
              "Time": 160760.0,
              "V1": -0.6744660646,
              "V2": 1.4081050197,
              "V3": -1.1106220536,
              "V4": -1.3283657784,
              "V5": 1.3889960325,
              "V6": -1.3084390671,
              "V7": 1.8858789027,
              "V8": -0.6142329663,
              "V9": 0.3116522125,
              "V10": 0.6507570036,
              "V11": -0.8577846615,
              "V12": -0.2299614458,
              "V13": -0.1998170048,
              "V14": 0.2663713263,
              "V15": -0.0465441685,
              "V16": -0.7413980897,
              "V17": -0.6056166441,
              "V18": -0.3925681879,
              "V19": -0.162648311,
              "V20": 0.3943218208,
              "V21": 0.0800842396,
              "V22": 0.8100335956,
              "V23": -0.2243272304,
              "V24": 0.7078992374,
              "V25": -0.1358370227,
              "V26": 0.0451021965,
              "V27": 0.5338372191,
              "V28": 0.2913192526,
              "Amount": 23.0
            }
            """;

    @BeforeAll
    static void setup() {
        // Yerelde denemek için: -DbaseUrl=http://127.0.0.1:5000
        RestAssured.baseURI = System.getProperty(
            "baseUrl", "https://credit-card-fraud-detection-gtyp.onrender.com");
    }

    @Test
    void shouldLoadHomePage() {
        given()
        .when()
            .get("/")
        .then()
            .statusCode(200)
            .body(containsString("FraudGuard"));
    }

    @Test
    void shouldReportModelReady() {
        given()
        .when()
            .get("/api/health")
        .then()
            .statusCode(200)
            .body("status", equalTo("ok"))
            .body("model_ready", equalTo(true))
            .body("feature_count", equalTo(30));
    }

    @Test
    void shouldDetectFraudTransaction() {
        given()
            .contentType(ContentType.JSON)
            .body(FRAUD_TRANSACTION)
        .when()
            .post("/api/predict")
        .then()
            .statusCode(200)
            .body("is_fraud", equalTo(true))
            .body("label", equalTo("Şüpheli işlem"));
    }

    @Test
    void shouldAcceptNormalTransaction() {
        given()
            .contentType(ContentType.JSON)
            .body(NORMAL_TRANSACTION)
        .when()
            .post("/api/predict")
        .then()
            .statusCode(200)
            .body("is_fraud", equalTo(false))
            .body("label", equalTo("Normal işlem"));
    }

    @Test
    void shouldRejectInvalidTransaction() {
        given()
            .contentType(ContentType.JSON)
            .body("{\"Time\": \"abc\", \"Amount\": 149.99}")
        .when()
            .post("/api/predict")
        .then()
            .statusCode(400)
            .body("error", notNullValue());
    }
}
