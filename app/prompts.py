"""画图用的固定提示词。用户只选动物种类，不描述花色。改一个词都会改变画风，改完要重新看效果。"""
SPECIES = ("cat", "dog", "rabbit", "hamster", "parrot")
_WALK = "standing naturally on all four straight legs, legs slightly apart so that all four are visible, head up and facing forward, mouth closed, tail extended behind the body and fully visible"
POSE = {
    "cat": _WALK,
    "dog": _WALK,
    "rabbit": "on all fours in a relaxed natural crouch, all four paws on the ground, head up and facing forward, mouth closed, both ears and the tail fully visible",
    "hamster": "on all fours in a relaxed natural crouch, all four paws on the ground, head up and facing forward, mouth closed, both ears fully visible",
    "parrot": "standing upright naturally on both feet on the flat ground, both feet fully visible, wings folded against the body, head up and facing forward, beak closed, tail extended behind the body and fully visible",
}


def keep(species):
    s = (
        f"Keep exactly the same individual {species}: same face, same eye colour, same ear shape, same body build, same fur length and texture, same fur colours and markings in the same places. "
        "The two ears can differ: an ear that is folded or bent in the photo stays folded in the same way in all views, and an upright ear stays upright. "
        "The belly and groin are plain smooth fur with no genitals visible. "
        "Its mouth is closed and empty: remove anything it is holding or carrying in its mouth. "
        "Remove any clothes, collar, leash, plants and objects. Plain light gray background, soft even lighting without strong shadows, realistic photo, the whole animal inside the frame, nothing else in the picture."
    )
    return s.replace("ear shape", "beak shape").replace("fur", "feather") if species == "parrot" else s


def sheet(species):
    return (
        f"Create a 2 by 2 turnaround sheet of this same animal, with four separate full-body pictures of equal size. In all four pictures it holds the identical pose at the identical scale: {POSE[species]}. "
        "Top left: exact front view. Top right: exact left side view, facing left. Bottom left: exact back view. Bottom right: exact right side view, facing right. "
        "In both side views the whole head is in strict profile like a coin portrait: the nose points straight ahead along the body, only one eye is visible, and the head is never turned towards the camera. "
        f"Do not keep the original pose. No text, no borders, no overlapping. {keep(species)}"
    )


def face(species):
    return (
        f"<image1> is a real photo of one individual {species}. <image2> is a close-up of the same animal's head. Redraw <image2> with exactly the same framing, size, position, head pose and outline, looking straight at the camera, but correct the face so that it is unmistakably the individual in <image1>: "
        "same eye colour and eye shape, same nose, same muzzle, same markings and same fur colours in the same places. "
        "The mouth is closed and empty, nothing is held in it. Sharp focus, fine fur detail, soft even lighting, plain light gray background, nothing else in the picture."
    )
