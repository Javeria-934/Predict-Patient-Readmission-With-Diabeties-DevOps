<?php

declare(strict_types=1);

require __DIR__ . '/../src/autoload.php';

use Readmission\App;
use Readmission\Config;
use Readmission\MlClient;

ini_set('display_errors', '0');

$config = Config::fromEnv();
$app = new App($config, new MlClient($config->mlServiceUrl, $config->mlTimeoutSeconds));

[$status, $headers, $body] = $app->handle(
    $_SERVER['REQUEST_METHOD'],
    (string) parse_url($_SERVER['REQUEST_URI'], PHP_URL_PATH),
    (string) file_get_contents('php://input'),
    $_SERVER['HTTP_ORIGIN'] ?? '',
);

http_response_code($status);
header_remove('X-Powered-By');
foreach ($headers as $name => $value) {
    header("$name: $value");
}
echo $body;
