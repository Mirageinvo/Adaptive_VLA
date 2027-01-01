# Совместимость Stack Cans с драйвером MIPT

Проверены локальные копии `mipt-main`, `mipt-pyagxarm-test` и `pi05-inference`. Они находятся в `C:\Users\Andrei\Desktop\tmp_rob`. В текущем окружении нет ROS и доступа к ПК робота. Версию работающего контейнера, наблюдения и аппаратный останов нужно подтвердить на стенде.

## Что подтверждено по исходникам

| Узел | Контракт V3 и сверка |
| --- | --- |
| Команды правой руки | `mipt-main/services/drivers/arms/piper_sdk_node.py` принимает `sensor_msgs/msg/JointState` на `/fr/joint_ctrl_single`. Узел `/fr/piper` также публикует статус. Команда содержит шесть углов в рад и ширину в м. Седьмое значение `velocity` задаёт процент скорости, а седьмое `effort` усилие захвата. Для приёма команды нужны включённые приводы, корректные поля и возраст команды `0 ≤ age < 150 мс`. Публикация команды не даёт подтверждения её исполнения. |
| Вариант с сервисом | `mipt-pyagxarm-test/services/drivers/arms/piper_sdk_node.py` использует `/fr/driver_command` типа `motion_interfaces/srv/DriverCommand`. Для V3 нужен вариант графа `joint_state_topic`. При обнаружении варианта с сервисом или неоднозначного графа `probe-driver` возвращает код 2. |
| Суставы и скорости | `mipt-main/services/drivers/arms/arms.launch.py` переназначает обратную связь ведомых на `/fl/joint_states` и `/fr/joint_states`. В сообщении должны быть семь уникальных имён `joint1`…`joint6`, `gripper` и конечные значения позиции. Драйвер заполняет `velocity` шестью скоростями моторов в рад/с и нулём для захвата, если свежи все шесть измерений. При пропуске поле может быть пустым. Для исполнения справа нужны фактические скорости. Пропуски приводят к отказу V3. |
| Метки времени | Main ставит в `JointState` более раннюю метку из углов и ширины. Таймер драйвера с периодом 5 мс может повторять исходную метку, которую V3 не засчитывает как новое наблюдение. В V3 по умолчанию возраст данных до 150 мс и разброс трёх меток до 80 мс. Нужно проверить реальные метки обеих камер и правой руки в одном времени ROS. |
| Камеры | `/head_camera/color/image_raw` и `/fr_camera/color/image_raw` должны публиковать `sensor_msgs/msg/Image`, 640 × 480, `rgb8` либо `bgr8`. Граф и названия сверены со старым `pi05-inference/robot_bridge.py` и `robot_core.py`. На исторической установке цвет приходил из ROS 1 через `camera-bridge`. |
| Статус | Тот же `/fr/piper` публикует `/fr/arm_status` типа `piper_msgs/msg/PiperStatusMsg`. Нужны нулевые `arm_status` и `err_code`, поля флагов угловых пределов и связи шести моторов. Критерии V3 заданы в `Inputs.report_status`. |
| Разрешение оператора | V3 подписывается на станционный `std_msgs/msg/Bool` с непрерывным актуальным сигналом. В изученных копиях подходящий издатель не обнаружен. `mipt-main/services/safety/safety.py` применяет deadman к скорости базы и пересылает команды рук. Heartbeat в `services/manipulation` относится к тому сервису и не используется клиентом V3. При превышении окна свежести или отзыве разрешения после взвода клиент прекращает попытку. |

Основные реализации проверены по классам и функциям в [V3-клиенте](piper_robot.py) и [контроллере](piper_control.py). SHA-256 файла `services/drivers/arms/piper_sdk_node.py` для локального main — `9eda1bfad3ce8fad509cf24b6aec4cf8085c5f65bf8e97eacc4134834ad2d2f1`, для test — `0d42e7ac469a424ebe73f2943da6aca6d4c7929c4b524a708b9b52f9f96fe3a0`. Для старого `pi05-inference/robot_bridge.py` — `31f7bd6ceb8248b4a69d7bb1718398815ab4b5b7e125278af2fa2cd9051e4d3b`. В историческом дампе установленный драйвер ближе к main и имеет локальное отличие в настройке SDK. Сравните файл внутри активного контейнера и граф ROS, даже если название ветки известно.

## Источник разрешения и владение командами

По локальным исходникам и архиву `ROBOT_AGENT_HANDOFF.md` найдены четыре разных механизма.

| Источник | Что реально проверяется |
| --- | --- |
| `mipt-main`, PiPER Enable и `/safety/arms/status` | Enable однократно включает приводы и подтверждает это по свежему статусу шести моторов. Драйвер отбрасывает входящие команды старше 150 мс. `/safety/arms/status` публикует постоянную диагностику режима `passthrough`, включая периоды без команд руки. Удержание кнопки оператором этими сигналами не определяется. |
| `mipt-main`, пульт Tracer2 и deadman базы | `/tracer_rc_status` содержит данные CAN для пульта базы. SWA включает режим ручного перемещения, SWB разрешает управление базой по CAN. Подтверждённого признака «кнопка руки удерживается и радиоканал жив» в исходниках нет. Deadman в `safety.py` отслеживает входящий `Twist` базы с порогом 300 мс. |
| `mipt-pyagxarm-test`, `motion_id` и heartbeat | Heartbeat поддерживает активную операцию предустановленной позы. Ветка связывает команды с `motion_id`, проверяет тайм-аут и запрашивает `HOLD` через `/fr/driver_command`. V3 работает с топиковой версией драйвера. |
| `pi05-inference` и WebXR | Старый мост отдельно останавливает выдачу команд. WebXR-джойстик используется страницей телеуправления. Подтверждённого физического источника разрешения правой руки для V3 в них нет. |

Проверенная копия `mipt-main/services/safety/safety.py` имеет SHA-256 `0472932c153ce5951e4282c7902b94ccc79c291170fc28240ea1d7d2f90ff1bb`, файл `mipt-main/compose.yaml` — `616bc58500cfb3642af5ffacc9b125409112d0ced4014b11ab5a2661d13c8181`.

**Маршрут команд.** В `mipt-main/compose.yaml` сервис `safety` включён по умолчанию. `ArmGate` сразу создаёт издателей `/fr/joint_ctrl_single` и `/fl/joint_ctrl_single`, даже пока подписка `/arms/fr/joint_cmd` не получала команд. Если владелец подтвердил этот прокси и включил `PIPER_COMMAND_ROUTE=mipt-safety`, V3 публикует правую команду на вход `/arms/fr/joint_cmd`. На входе до запуска не должно быть издателей, в исполнении V3 должен быть единственным. На выходе `/fr/joint_ctrl_single` единственным издателем должен быть подтверждённый узел `/safety`, а получателем — PiPER. Для прямого маршрута, когда он согласован и прокси правой руки отсутствует, сохраняется проверка исключительного издателя `/fr/joint_ctrl_single`. Маршрут выбирается по живому графу. Сервисный вариант `driver_command_service` остаётся несовместим с V3.

**Вход от оператора.** Для отдельного программного сигнала допуска подходит одобренная владельцем проводная кнопка с возвратом или педаль. Она должна предоставлять моментальное состояние через свой локальный Linux input-узел. Отпускание, отключение кабеля, потерю процесса, прекращение передачи и подключение заново проверяют без публикации команд руки. Наличие такого устройства на стенде пока не подтверждено. Для Linux evdev системный вызов `EVIOCGKEY` читает текущее состояние клавиши, а после исчезновения узла открытый дескриптор возвращает ошибку. Если у беспроводного устройства при пропадании связи USB-приёмник остаётся перечисленным в системе, проверка USB-узла не подтверждает состояние кнопки. Источник `Joy` с автоматическими повторами также может переиздавать сохранённое состояние до события удаления устройства. [Документация Linux input](https://docs.kernel.org/input/event-codes.html) · [Драйвер Linux evdev](https://github.com/torvalds/linux/blob/master/drivers/input/evdev.c) · [Реализация ROS Joy](https://github.com/ros-drivers/joystick_drivers/blob/ros2/joy/src/joy.cpp)

Программный допуск прекращает новые публикации V3. Отдельный аппаратный останов, поведение руки при удержании груза, остановка уже принятой драйвером команды и отключение ведущих рук подлежат проверке владельцем установки.

### Проводной источник

Владелец стенда задаёт локальный `operator.json` с четырьмя параметрами оборудования и топиком. `device` — стабильный путь проводного устройства под `/dev/input/by-id`, `usb_vendor` и `usb_product` — шестнадцатеричные идентификаторы, `key_code` — код его моментальной кнопки EV_KEY. `topic` рекомендуется `/piper/operator_interlock`. Значения нужно снять с реального устройства в рабочем контейнере, не копировать код кнопки другой модели. Контейнеру достаточно доступа на чтение к выбранному input-узлу.

```bash
"${PIPER_V3_PYTHON:-python3}" -m experiments.real_robot.operator_interlock /path/to/operator.json --check
"${PIPER_V3_PYTHON:-python3}" -m experiments.real_robot.operator_interlock /path/to/operator.json
```

Для стандартной конфигурации V3 уже использует топик `/piper/operator_interlock` и имя издателя `/piper_operator_interlock`. При другом топике задайте `PIPER_INTERLOCK`. Для существующего согласованного станционного издателя укажите его полное имя через `PIPER_INTERLOCK_NODE`. До пилота с остановленным исполнителем проверьте в ROS три состояния. После отпущенной кнопки удержание даёт положительный сигнал только от одного издателя. Отпускание даёт отрицательный сигнал. При выдёргивании кабеля во время удержания положительный сигнал исчезает. Подключение и удержание не возобновляют прерванную попытку. Время отказа измеряется на фактическом стенде. При неизвестном устройстве, ненадёжном отпускании или неправильном графе `execute` остаётся закрыт.

Humble `rclpy` передаёт callback метки отправки и получения, а граф содержит GID конечной точки. По ним можно закрепить единственный разрешённый источник и заметить появление конкурента либо замену узла. Передача GID конкретного сообщения зависит от версии `rclpy`; у Humble этой метаинформации нет. Проверка графа не аутентифицирует участников DDS. Контур и домен должны оставаться под контролем владельца стенда. [Callback сообщения Humble](https://github.com/ros2/rclpy/blob/humble/rclpy/src/rclpy/subscription.cpp#L124-L127) · [Информация о конечной точке Humble](https://github.com/ros2/rclpy/blob/humble/rclpy/rclpy/topic_endpoint_info.py#L110-L123)

## Среда Ubuntu

В историческом дампе хост использовал Ubuntu 20.04.6 с ROS 1 Noetic, а драйвер и клиент ROS 2 работали в Docker. В Dockerfile драйвера база `ros:humble`, установлен SciPy, оверлей собирает `piper_msgs`. V3 использует Python 3.10 или новее. Для штатных сборок Humble на Jammy берите Python 3.10 из среды с импортируемым `rclpy` и тем же оверлеем сообщений. Jammy 22.04 — целевая Ubuntu для пакетов Humble, а базовые версии Python различаются между Jammy и Focal. [Официальная установка Humble](https://github.com/ros2/ros2_documentation/blob/humble/source/Installation/Ubuntu-Install-Debs.rst) · [ROS REP 2000](https://reps.openrobotics.org/rep-2000/#humble-hawksbill-may-2022-may-2027)

На клиенте нужны NumPy, SciPy, Pillow, `grpcio==1.73.1`, `protobuf==6.31.1`, а также `sensor_msgs`, `std_msgs`, `piper_msgs`. Для генерации файлов RPC нужен `grpcio-tools==1.73.1`. FFmpeg используется для экспорта видео после попытки. Проверяйте импорты в той же среде, где будет запускаться клиент. [Окружение PiPER V3](PIPER_V3.md)

## Чтение графа перед пилотом

Запускайте из корня Adaptive_VLA в уже подготовленной среде ROS 2. Команды читают настройки, граф и сообщения. Замер `topic hz` включает повторы `header.stamp`. Для камер, суставов и статуса V3 использует профиль sensor data. Подписка interlock хранит только последний образец и проверяет метку его отправки. После отпускания адаптер удерживает отзыв минимум 200 мс, чтобы быстрое повторное нажатие не скрыло отзыв от watchdog на 150 мс. [Документация Humble по QoS](https://github.com/ros2/ros2_documentation/blob/humble/source/Concepts/Intermediate/About-Quality-of-Service-Settings.rst)

```bash
cat /etc/os-release
printf 'ROS_DISTRO=%s ROS_DOMAIN_ID=%s RMW_IMPLEMENTATION=%s\n' \
    "${ROS_DISTRO:-}" "${ROS_DOMAIN_ID:-}" "${RMW_IMPLEMENTATION:-}"
"${PIPER_V3_PYTHON:-python3}" -c 'import sys, grpc, numpy, scipy, PIL, rclpy; from google.protobuf import __version__ as pb; from sensor_msgs.msg import Image, JointState; from std_msgs.msg import Bool; from piper_msgs.msg import PiperStatusMsg; assert sys.version_info >= (3, 10); print(sys.executable, sys.version, grpc.__version__, pb, numpy.__version__, scipy.__version__, PIL.__version__)'
bash experiments/real_robot/run_piper_v3.sh probe-driver --discovery-s 5
ros2 topic info -v /arms/fr/joint_cmd
ros2 topic info -v /fr/joint_ctrl_single
ros2 topic info -v /fr/arm_status
ros2 service list -t
for topic in /fr/joint_states; do
    timeout 5s ros2 topic echo "$topic" --once --qos-profile sensor_data
done
for topic in /head_camera/color/image_raw /fr_camera/color/image_raw; do
    timeout 5s ros2 topic echo "$topic" --once --qos-profile sensor_data --no-arr
done
timeout 5s ros2 topic echo /fr/arm_status --once --qos-profile sensor_data
if [[ -n "${PIPER_INTERLOCK:-}" ]]; then
    ros2 topic info -v "$PIPER_INTERLOCK"
    timeout 5s ros2 topic hz "$PIPER_INTERLOCK" --window 30
fi
```

После проверки кнопки используйте предпусковую диагностику с тем же `PIPER_COMMAND_ROUTE`, что у запланированного пилота. Для подтверждённого штатного прокси это `PIPER_COMMAND_ROUTE=mipt-safety`. Диагностика работает без издателя команд руки. После её прохождения короткий пилот проверяет фактическую своевременность тиков, поскольку проверка ROS-графа на каждом тике использует время локального процесса.

Для исторического контейнера имя было `drivers-arms`, рабочий каталог образа main — `/ws`. Если эти имена подтверждены, снимите идентификатор живого образа и хеши непосредственно внутри него.

```bash
docker inspect -f '{{.State.Running}} {{.Image}}' drivers-arms
docker exec drivers-arms sha256sum /ws/piper_sdk_node.py /ws/arms.launch.py
```

До выезда уточните имя контейнера, его образ, рабочий ROS-домен, совместимость QoS, наличие живых углов и скоростей, источник `PIPER_INTERLOCK`, маршрут команд и ответственное лицо. В ходе проверки с владельцем подтвердите отзыв разрешения, аппаратный останов, изоляцию ведущих рук, отсутствие конкурирующего издателя, корректность нуля захвата и удержание при потере публикаций. Драйвер main отбрасывает запоздалые новые команды. Остановка публикации и физическая остановка уже полученной цели проверяются отдельно. [Порядок запуска и регистрации попыток](PIPER_V3.md)
